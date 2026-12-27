"""Synthetic AMReX plotfiles for reader tests and stellar calibration."""

import numpy as np
from astropy import units as u


def plot(path, eos="multigamma", refine=False, momentum="yz", time=1):
    """Write a 2³ grid with selected momenta and optional single-cell refinement."""
    fields = {
        "gasDensity": 5.021319e-24,
        "gasInternalEnergy": 8.283894e-12,
        "scalar_0": 3.347546e-24,
        "scalar_1": 1.6728620616289998e-24,
        "scalar_2": 9.10938371e-28,
        "radEnergy-Group0": 0,
        "radEnergy-Group1": 0,
        "radEnergy-Group2": 0,
    }
    if "y" in momentum:
        fields["y-GasMomentum"] = 5.021319e-18  # +10 km/s
    if "z" in momentum:
        fields["z-GasMomentum"] = -2.5106595e-18  # -5 km/s
    (path / "metadata.yaml").write_text(
        "units: {unit_length: 1, unit_mass: 1, unit_time: 1, unit_temperature: 1}\n"
        f"eos: {{backend: {eos}}}\n"
    )
    pc = u.pc.to(u.cm)
    box = "((0,0,0) (1,1,1) (0,0,0))"
    n = len(fields)
    width = [pc, pc / 2] if refine else [pc]
    bounds = box + (" ((0,0,0) (3,3,3) (0,0,0))" if refine else "")
    lines = [
        "HyperCLaw-V1.1", str(n), *fields, "3", str(time * u.Myr.to(u.s)), str(len(width) - 1),
        "0 0 0", f"{2*pc} {2*pc} {2*pc}", "2" if refine else "", bounds,
        "0 0" if refine else "0", *(f"{d} {d} {d}" for d in width), "0", "0",
    ]
    header = f"FAB ((8, (64 11 52 0 1 12 0 1023)),(8, (8 7 6 5 4 3 2 1))){box} {n}\n"
    values = np.repeat(list(fields.values()), 8).astype("<f8")
    for i, d in enumerate(width):
        lines.extend([f"{i} 1 0", "0", *[f"0 {2*d}"] * 3, f"Level_{i}/Cell"])
        level = path / f"Level_{i}"
        level.mkdir()
        (level / "Cell_H").write_text(
            f"Version_Two_Dot_Zero_double\n1\n{n}\n0\n(1 0\n{box}\n)\n1\n"
            "FabOnDisk: Cell_D_00000 0\n"
        )
        (level / "Cell_D_00000").write_bytes(header.encode() + values.tobytes())
    (path / "Header").write_text("\n".join(lines) + "\n")


def stellar_plot(path, stages=(3, 3, 1, 2, 0, 4, 3, 0, 1)):
    """Two birth sites, split low-mass particles and drifting massive stars."""
    plot(path, "tabulated", time=30)
    stars = path / "StochasticStellarPop_particles"
    (stars / "Level_0").mkdir(parents=True)
    names = ["mass", "vx", "vy", "vz", "birth_time", "death_time"]
    names += [f"{event}_{a}" for event in ("birth", "death") for a in "xyz"]
    names += ["death_density", "mass_at_birth", "luminosity_0"]
    header = ["Version_Two_Dot_One_double", "3", str(len(names)), *names]
    header += ["1", "evolution_stage", "1", "9", "10", "0", "1", "0 9 0"]
    (stars / "Header").write_text("\n".join(header) + "\n")
    ids = np.array([[i, 0, stage] for i, stage in enumerate(stages, 1)], dtype="<i4")
    fields = np.zeros((9, 3 + len(names)), dtype="<f8")
    pc, myr = u.pc.to(u.cm), u.Myr.to(u.s)
    fields[:, :3] = pc
    fields[:, 0] = np.arange(1, 10) * 0.2 * pc
    fields[:, 3 + names.index("birth_x")] = np.repeat([0.5, 1.5], [6, 3]) * pc
    fields[:, 3 + names.index("birth_time")] = 5 * myr
    fields[:, 3 + names.index("death_time")] = np.array([0, 0, 35, 15, 10, 0, 0, 31, 30]) * myr
    fields[:, 3 + names.index("mass_at_birth")] = np.array([20, 40, 10, 20, 30, 80, 15, 12, 15]) * 1.9884e33
    (stars / "Level_0/DATA_00000").write_bytes(ids.tobytes() + fields.tobytes())
