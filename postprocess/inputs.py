"""Match each proposed measurement to the fields it actually uses."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import lines, view

NO_HOT = f"no hot ionised cells (T >= {lines.XRAY_MIN:g} K) or xray_emissivity"
GROUPS = {"hi": ["hi"], "ha": ["ha"], "visible": ["g", "r", "i"], "nir": ["J", "H", "Ks"]}
SPECTRAL = sum(GROUPS.values(), [])
GROUPS["xray"] = ["xray"]  # optional, integrated energy band only
BANDS = SPECTRAL + ["xray"]
GAS = ["gas_x", "size", "temp"]
STARS = ["star_x", "age", "birth_mass", "star_Z"]


def _part(index, count):
    """Use consecutive numbers and record the expected number of files."""
    return f"part-{index:04d}-of-{count:04d}.npz"


def save(path, data, parts=1):
    """Write a single NPZ or split each row sequence in the same order."""
    if not 1 <= parts <= 9999:
        raise ValueError("--parts must be between 1 and 9999")
    if parts == 1:
        if path.suffix != ".npz":
            raise ValueError("choose a new .npz file")
        with path.open("xb") as target:
            np.savez_compressed(target, **data)
        return
    if path.exists() or path.suffix:
        raise ValueError("provide a new directory name for a split sample")
    chunks = {key: np.array_split(values, parts) for key, values in data.items()}
    with TemporaryDirectory(dir=path.parent) as tmp:
        folder = Path(tmp) / "sample"
        folder.mkdir()
        for i in range(parts):
            fields = {key: arrays[i] for key, arrays in chunks.items()}
            np.savez_compressed(folder / _part(i + 1, parts), **fields)
        folder.rename(path)


def _npz(path):
    """Read a complete sample, rejecting missing pieces and inconsistent fields."""
    if path.is_dir():
        files = sorted(path.glob("part-*-of-*.npz"))
        expected = [path / _part(i + 1, len(files)) for i in range(len(files))]
        if not files or files != expected:
            raise ValueError("need all numbered NPZ parts or a QUOKKA --profile")
        chunks = [_npz(file) for file in files]
        if any(part.keys() != chunks[0].keys() for part in chunks):
            raise ValueError("inconsistent fields across NPZ parts")
        return {key: np.concatenate([part[key] for part in chunks]) for key in chunks[0]}

    if path.suffix != ".npz":
        raise ValueError("provide a .npz file or specify --profile dtype3d or disk")
    snapshot = np.load(path, allow_pickle=False)
    if not isinstance(snapshot, np.lib.npyio.NpzFile):
        raise ValueError("expected an NPZ archive of named fields")
    with snapshot as f:
        return {k: f[k] for k in f.files}


def read(path, profile="npz", stellar_z=None, stellar_mode="ensemble"):
    """Load physical arrays. A supplied stellar metallicity may fill a missing field."""
    if profile == "npz":
        path = Path(path)
        if path.match("part-*-of-*.npz"):
            raise ValueError("pass the sample directory, not an individual NPZ part")
        data = _npz(path)
    else:
        from . import quokka

        data = quokka.load(path, profile, stellar_mode)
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
        if name in ("size", "temp", "spin_temp", "birth_mass") and np.any(a <= 0):
            return f"{name} must be positive"
        if name in ("nhi", "ne", "nhii", "star_av", "gas_av", "xray_emissivity") and np.any(a < 0):
            return f"{name} must be non-negative"
    if "age" in fields and "is_single" not in data:
        for name, low, high in [("age", 0, 20000), ("star_Z", 1e-4, 0.05)]:
            values = data[name]
            if np.any((values < low) | (values > high)):
                return f"{name} outside BC03 range [{low}, {high}]"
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


def assess(data, dust=False, inclination=90, hi_model="thin", spin_temp=None):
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
    hi_fields = gas + ["nhi"]
    if hi_model == "transfer":
        hi_fields += [key for key in ("gas_y", "gas_z") if key not in gas]
        if spin_temp is None and "spin_temp" in data:
            hi_fields.append("spin_temp")
    hi = problem(data, hi_fields)
    ha = problem(data, gas + ["nhii", "ne"])
    if not ha and not np.any((data["temp"] >= lines.HA_MIN) & (data["temp"] <= lines.HA_MAX)):
        ha = "no cells in the H-alpha model range 500–30000 K"
    spatial = [name for name in gas if name not in ("temp", "vy", "vz")]
    if "xray_emissivity" in data:
        xray = problem(data, spatial + ["xray_emissivity"])
    else:
        xray = problem(data, spatial + ["temp", "ne", "nhii"])
        if not xray and not np.any((data["temp"] >= lines.XRAY_MIN) & (data["ne"] > 0) & (data["nhii"] > 0)):
            xray = NO_HOT
    light = problem(data, stars)
    if dust:
        issue = _screen(data, inclination)
        if "av_per_pc" in data:
            ha = ha or issue
            light = light or issue or problem(data, ["star_x", "star_y", "star_z"])
        else:
            ha = ha or issue or problem(data, ["gas_x", "gas_av"])
            light = light or issue or problem(data, ["star_x", "star_av"])
    return {"hi": hi, "ha": ha, "visible": light, "nir": light, "xray": xray}


def choose(request, status):
    """Expand groups, preserve order and reject an invalid request in its entirety."""
    # Preserve all eight spectra on legacy discs that lack hot gas.
    full = SPECTRAL if status["xray"] == NO_HOT else BANDS
    choices = {**GROUPS, **{b: [b] for b in BANDS}, "all": full}
    supported = {b: status[group] for group, names in GROUPS.items() for b in names}
    if request == ["auto"]:
        request = [b for b in BANDS if not supported[b]]
    if not request:
        raise ValueError("no bands selected or available. Use --bands hi ha visible nir xray, all or auto")
    selected = []
    for key in request:
        if key not in choices:
            raise ValueError(f"unknown band {key!r}. Choose hi ha visible nir xray g r i J H Ks, all or auto alone")
        selected.extend(choices[key])
    errors = [f"{g} ({status[g]})" for g in GROUPS if status[g] and set(GROUPS[g]).intersection(selected)]
    if errors:
        raise ValueError("incompatible input for " + ", ".join(errors))
    return list(dict.fromkeys(selected))
