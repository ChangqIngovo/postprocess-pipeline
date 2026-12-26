"""Match each proposed measurement to the fields it actually uses."""

from pathlib import Path

import numpy as np

from . import lines, view

GROUPS = {"hi": ["hi"], "ha": ["ha"], "visible": ["g", "r", "i"], "nir": ["J", "H", "Ks"]}
BANDS = sum(GROUPS.values(), [])
GAS = ["gas_x", "size", "temp"]
STARS = ["star_x", "age", "birth_mass", "star_Z"]


def read(path, profile="npz", stellar_z=None):
    """Load physical arrays. A supplied stellar metallicity may fill a missing field."""
    if profile == "npz":
        if Path(path).suffix != ".npz":
            raise ValueError("provide a .npz file or specify --profile dtype3d or disk")
        snapshot = np.load(path, allow_pickle=False)
        if not isinstance(snapshot, np.lib.npyio.NpzFile):
            raise ValueError("expected an NPZ archive of named fields")
        with snapshot as f:
            data = {k: f[k] for k in f.files}
    else:
        from . import quokka

        data = quokka.load(path, profile)
    if stellar_z is not None:
        if "star_Z" in data or "age" not in data:
            raise ValueError("--stellar-z requires stellar ages and no existing star_Z")
        data["star_Z"] = np.full(data["age"].shape, stellar_z, dtype=float)
    return data


def problem(data, fields):
    """Give the first reason a set of fields cannot support a measurement."""
    missing = [name for name in fields if name not in data]
    if missing:
        return "missing " + ", ".join(missing)
    for name in fields:
        a = data[name]
        if a.ndim != 1 or not a.size or a.shape != data[fields[0]].shape:
            return f"{name} must be a nonempty 1D array aligned with {fields[0]}"
        if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            return f"{name} must be finite and real"
        if name in ("size", "temp", "birth_mass") and np.any(a <= 0):
            return f"{name} must be positive"
        if name in ("nhi", "ne", "nhii", "star_av", "gas_av") and np.any(a < 0):
            return f"{name} must be non-negative"
    if "age" in fields:
        for name, low, high in [("age", 0, 20000), ("star_Z", 1e-4, 0.05)]:
            values = data[name]
            if np.any((values < low) | (values > high)):
                return f"{name} outside BC03 range [{low}, {high}]"
    if "nhii" in fields and not np.any((data["temp"] >= lines.HA_MIN) & (data["temp"] <= lines.HA_MAX)):
        return "no cells in the H-alpha model range 500–30000 K"
    return ""


def _screen(data, inclination):
    """Validate a volume opacity or the viewing angle of stored foreground screens."""
    if "av_per_pc" in data:
        from . import extinction

        try:
            extinction.validate(data)
        except ValueError as exc:
            return str(exc)
        return ""
    angle = np.asarray(data.get("av_inclination", 90))
    if angle.size != 1 or angle.dtype.kind not in "iuf" or not np.isclose(angle.item(), inclination, rtol=0, atol=1e-5):
        return f"need av_per_pc or a foreground screen with av_inclination={inclination:g}"
    return ""


def assess(data, dust=False, inclination=90):
    """Only require components with nonzero coefficients in this projection."""
    view.direction(inclination)
    gas = GAS.copy()
    stars = STARS.copy()
    if inclination < 90:
        gas += ["gas_y", "vz"]
        stars += ["star_y"]
    if inclination > 0:
        gas += ["gas_z", "vy"]
        stars += ["star_z"]
    hi = problem(data, gas + ["nhi"])
    ha = problem(data, gas + ["nhii", "ne"])
    light = problem(data, stars)
    if dust:
        issue = _screen(data, inclination)
        if "av_per_pc" in data:
            ha = ha or issue
            light = light or issue or problem(data, ["star_x", "star_y", "star_z"])
        else:
            ha = ha or issue or problem(data, ["gas_x", "gas_av"])
            light = light or issue or problem(data, ["star_x", "star_av"])
    return {"hi": hi, "ha": ha, "visible": light, "nir": light}


def choose(request, status):
    """Expand groups, preserve order and reject an invalid request in its entirety."""
    choices = {**GROUPS, **{b: [b] for b in BANDS}, "all": BANDS}
    supported = {b: status[group] for group, names in GROUPS.items() for b in names}
    if request == ["auto"]:
        request = [b for b in BANDS if not supported[b]]
    if not request:
        raise ValueError("no bands selected or available. Use --bands hi ha visible nir, all or auto")
    selected = []
    for key in request:
        if key not in choices:
            raise ValueError(f"unknown band {key!r}. Choose hi ha visible nir g r i J H Ks, all or auto alone")
        selected.extend(choices[key])
    errors = [f"{g} ({status[g]})" for g in GROUPS if status[g] and set(GROUPS[g]).intersection(selected)]
    if errors:
        raise ValueError("incompatible input for " + ", ".join(errors))
    return list(dict.fromkeys(selected))
