"""Read two explicit 3D CGS plotfile layouts from quokka-astro/quokka@ee7e2ed.

dtype3d: DTypeFront3D test only. Selecting it asserts the handwritten H/H+/e
network. No species names are encoded in generic QUOKKA scalar indices.
disk: DiskGalaxy stars formed during the run only. CIC particles mix old
stars and dark matter. Neither stellar metallicity nor gas ionization is
imputed. Supply --stellar-z separately for stellar observations.

Coordinates retain the plotfile origin. For line spectra, an edge-on
view uses vy, a face-on view uses vz and intermediate inclinations use
both. Band selection checks the required components for the chosen view.
"""

from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.constants import k_B


def load(path, profile):
    """Return flat arrays for one supported QUOKKA AMReX directory."""
    if profile not in ("dtype3d", "disk"):
        raise ValueError("choose a QUOKKA profile: dtype3d or disk")
    try:
        import yaml
        import yt
    except ImportError as exc:
        raise ValueError("QUOKKA reading needs yt>=4.4.4 and PyYAML") from exc

    try:
        meta = yaml.safe_load((Path(path) / "metadata.yaml").read_text())
        units = ("unit_length", "unit_mass", "unit_time", "unit_temperature")
        if any(float(meta["units"][key]) != 1 for key in units):
            raise ValueError("expected CGS units in metadata.yaml")
        expected = "multigamma" if profile == "dtype3d" else "tabulated"
        if meta["eos"]["backend"] != expected:
            raise ValueError(f"{profile} requires the {expected} EOS")
        ds = yt.load(str(path))
        if ds.dimensionality != 3 or ds.geometry != "cartesian":
            raise ValueError("expected a 3D Cartesian plotfile")
        return _gas(ds) if profile == "dtype3d" else _stars(ds)
    except Exception as exc:
        # Both malformed AMReX headers and yt field errors reach the CLI here.
        raise ValueError(f"cannot read {profile} plotfile {path}: {exc}") from exc


def _gas(ds):
    """Read leaf cells in kpc, pc, km/s, K and cm^-3 for DTypeFront3D."""
    fields = {name for kind, name in ds.field_list if kind == "boxlib"}
    for prefix in ("scalar_", "radEnergy-Group"):
        names = {name for name in fields if name.startswith(prefix)}
        if names != {f"{prefix}{i}" for i in range(3)}:
            raise ValueError(f"DTypeFront3D expects {prefix}0, 1, 2")

    data = ds.all_data()  # yt masks coarse cells covered by refinement.
    gas = {f"gas_{a}": data["index", a].to_value("kpc") for a in "xyz"}
    gas["size"] = data["index", "dx"].to_value("pc")
    for axis in ("dy", "dz"):
        if not np.allclose(gas["size"], data["index", axis].to_value("pc"), atol=0):
            raise ValueError("expected cubic AMR cells")

    rho = data["boxlib", "gasDensity"].d
    species = [data["boxlib", f"scalar_{i}"].d for i in range(3)]
    if not np.isfinite(rho).all() or np.any(rho <= 0) or any(np.any(s < 0) for s in species):
        raise ValueError("expected positive density and non-negative H, H+, e abundances")
    rho_sp = sum(species)  # QUOKKA src/hydro/EOS.hpp:304-315, g/cm³
    if not np.allclose(rho_sp, rho, rtol=1e-4, atol=0):
        raise ValueError("H, H+, e mass densities do not sum to gasDensity")

    # QUOKKA src/networks/thermophotochemistry_handwritten/network.hpp:30-43.
    masses = (1.673773e-24, 1.6728620616289998e-24, 9.10938371e-28)
    for key, s, mass in zip(("nhi", "nhii", "ne"), species, masses):
        gas[key] = s / mass  # Watt et al. arXiv:2612.10490, testDTypeFront3D.cpp:914
    n = gas["nhi"] + gas["nhii"] + gas["ne"]  # Watt et al. arXiv:2612.10490
    e = data["boxlib", "gasInternalEnergy"].d / rho  # Wibking & Krumholz arXiv:2110.01792
    gas["temp"] = e * rho_sp / (1.5 * n * k_B.cgs.value)  # Watt et al. arXiv:2612.10490
    # QUOKKA EOS.hpp:304-324 and :436, all three species have gamma = 5/3.
    for axis in "yz":
        key = f"{axis}-GasMomentum"
        if key in fields:  # Leave absent velocities unset for inclination checks.
            gas[f"v{axis}"] = data["boxlib", key].d / rho / 1e5
            # Momentum density to km/s, Wibking & Krumholz arXiv:2110.01792.
    return gas


def _stars(ds):
    """Read DiskGalaxy new-star positions, birth masses and ages only."""
    kind = "StochasticStellarPop_particles"
    if kind not in ds.particle_types_raw:
        raise ValueError(f"missing {kind} in DiskGalaxy output")
    data = ds.all_data()
    stars = {f"star_{a}": data[kind, f"particle_position_{a}"].to_value("kpc") for a in "xyz"}
    # QUOKKA src/particles/particle_types.hpp:232-255 stores grams and seconds.
    mass = data[kind, "particle_mass_at_birth"].d
    birth = data[kind, "particle_birth_time"].d
    stars["birth_mass"] = mass * u.g.to(u.Msun)  # He et al. arXiv:2509.18261, unit conversion
    stars["age"] = (ds.current_time.to_value("s") - birth) * u.s.to(u.Myr)  # He et al. arXiv:2509.18261
    return stars
