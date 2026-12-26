"""Build tiny AMReX plotfiles on disk and read them through the real yt frontend."""

import numpy as np
import pytest
from astropy import units as u

from postprocess.quokka import load

pytest.importorskip("yt", minversion="4.4.4")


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


def test_gas(tmp_path):
    """Check temperatures, ion densities, velocity sign and physical lengths."""
    plot(tmp_path, refine=True)
    data = load(tmp_path, "dtype3d")
    assert len(data["nhi"]) == 15  # 7 coarse + 8 fine cells
    np.testing.assert_allclose(np.sum(data["size"] ** 3), 8)  # pc³, no overlap
    for name, expected in {"nhi": 2, "nhii": 1, "ne": 1, "vy": 10, "vz": -5, "temp": 1e4}.items():
        np.testing.assert_allclose(data[name], expected, rtol=1e-6)
    np.testing.assert_allclose(np.unique(data["gas_x"]), [0.00025, 0.0005, 0.00075, 0.0015])


def test_line_cubes(tmp_path, monkeypatch):
    """Follow two AMR levels through the reader and recover both projected velocities."""
    from astropy.io import fits

    from postprocess import plots
    from postprocess.__main__ import main

    plot(tmp_path, refine=True)
    monkeypatch.setattr(plots, "plot", lambda folder: None)
    out = tmp_path / "obs"
    assert main(["observe", str(tmp_path), "--profile", "dtype3d", "--bands", "hi", "ha",
                 "--cube", "-i", "0", "90", "--pixel-pc", "0.5", "--out", str(out)]) == 0
    for folder, speed in (("i0", -5), ("i90", 10)):
        for band in ("hi", "ha"):
            with fits.open(out / folder / f"{band}_cube.fits") as f:
                assert f[0].header["PROFILE"] == "dtype3d"
                if band == "hi":
                    assert f[0].header["HIMODEL"] == "transfer"
                np.testing.assert_allclose(f["MOMENT1"].data, speed, atol=1e-5)
                # The 2 pc square covers four pixel widths. The outer pixels may be partial.
                m0 = f["MOMENT0"].data
                edges = (np.arange(len(m0) + 1) - len(m0) / 2) * 0.5  # pc from centre
                width = np.diff(np.clip(edges, -1, 1))  # intersection with the gas square
                area = np.outer(width, width)
                np.testing.assert_allclose(m0 / m0.sum(), area / 4, rtol=1e-6)


@pytest.mark.parametrize("momentum", ["y", "z", ""])
def test_missing_momentum(tmp_path, momentum):
    """Read each velocity independently without assuming missing values are zero."""
    plot(tmp_path, momentum=momentum)
    data = load(tmp_path, "dtype3d")
    assert {"vy", "vz"}.intersection(data) == {f"v{a}" for a in momentum}
    for axis in momentum:
        np.testing.assert_allclose(data[f"v{axis}"], 10 if axis == "y" else -5)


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


def test_ensemble(tmp_path):
    """Include the birth mass of a remnant once, at its event's composite positions."""
    stellar_plot(tmp_path)
    data = load(tmp_path, "disk")
    np.testing.assert_allclose(data["star_x"], [0.0002, 0.0004, 0.0014])
    np.testing.assert_allclose(data["age"], 25)
    np.testing.assert_allclose(data["birth_mass"], [40, 80, 42])


def test_resolved(tmp_path):
    """Only luminous singles and low-mass composites contribute at their own positions."""
    stellar_plot(tmp_path)
    data = load(tmp_path, "disk", "resolved")
    np.testing.assert_array_equal(data["star_id"], [1, 2, 3, 7, 8])
    np.testing.assert_array_equal(data["star_cpu"], 0)
    np.testing.assert_array_equal(data["evolution_stage"], [3, 3, 1, 3, 0])
    np.testing.assert_array_equal(data["is_single"], [False, False, True, False, True])
    np.testing.assert_allclose(data["birth_mass"], [20, 40, 10, 15, 12])
    np.testing.assert_allclose(data["star_x"], [0.0002, 0.0004, 0.0006, 0.0014, 0.0016])


def test_incomplete_event(tmp_path):
    """A spatial cut can leave massive stars without a population tracer."""
    stellar_plot(tmp_path, (3, 3, 1, 2, 0, 4, 4, 0, 1))
    with pytest.raises(ValueError, match="incomplete birth event"):
        load(tmp_path, "disk")


@pytest.mark.parametrize("mode", ["ensemble", "resolved"])
def test_stellar_cube(tmp_path, monkeypatch, mode):
    """A mock Lλ = M spectrum counts each luminous mass exactly once."""
    import hashlib

    from astropy.io import fits

    from postprocess import plots, stars
    from postprocess.__main__ import main

    stellar_plot(tmp_path)
    monkeypatch.setattr(plots, "plot", lambda folder: None)
    grid = {"age": [0, 50], "Z": [0.01, 0.03], "wave": [3400, 25000], "sed": np.ones((2, 2, 2))}
    if mode == "resolved":
        mass = np.array([0.08, 1.0, 9.0, 120.0])
        grid["mass"] = mass
        grid["sed"] = grid["sed"][:, :, None, :] * mass[:, None]
    ssp = tmp_path / "tracks.npz"
    np.savez(ssp, **grid)
    out = tmp_path / "obs"
    args = [str(tmp_path), "--profile", "disk", "--stellar-mode", mode, "--stellar-z", "0.02", "--ssp", str(ssp)]
    assert main(["check", *args]) == 0
    assert main(["observe", *args, "--bands", "g", "--cube", "--pixel-pc", "0.1", "--out", str(out)]) == 0
    with fits.open(out / "g_cube.fits") as f:
        h = f[0].header
        assert h["STARMODE"] == mode and h["NEWSTARS"] and h["SSP"] == ssp.name
        assert h["SSPSHA"] == hashlib.sha256(ssp.read_bytes()).hexdigest()
        count = 97 if mode == "resolved" else 162
        expected = count * stars.LSUN / (4 * np.pi * (10 * u.Mpc.to(u.cm)) ** 2)
        np.testing.assert_allclose(f[0].data.sum(axis=(1, 2)), expected, rtol=1e-6, atol=0)
        assert np.count_nonzero(f[0].data[0]) == (5 if mode == "resolved" else 3)


def test_missing_stage(tmp_path):
    """A birth mass alone cannot distinguish a remnant from a population."""
    plot(tmp_path, "tabulated")
    stars = tmp_path / "StochasticStellarPop_particles"
    (stars / "Level_0").mkdir(parents=True)
    (stars / "Header").write_text(
        "Version_Two_Dot_One_double\n3\n2\nmass_at_birth\nbirth_time\n0\n0\n1\n2\n0\n1\n0 1 0\n"
    )
    values = [u.pc.to(u.cm)] * 3 + [u.Msun.to(u.g), 0.25 * u.Myr.to(u.s)]
    np.asarray(values, dtype="<f8").tofile(stars / "Level_0/DATA_00000")
    with pytest.raises(ValueError, match="evolution_stage"):
        load(tmp_path, "disk")


def test_profile(tmp_path):
    """Refuse wrong profiles, missing stellar populations and custom units."""
    plot(tmp_path, "tabulated")
    with pytest.raises(ValueError, match="multigamma"):
        load(tmp_path, "dtype3d")
    with pytest.raises(ValueError, match="StochasticStellarPop"):
        load(tmp_path, "disk")
    (tmp_path / "metadata.yaml").write_text("units: {unit_length: 100}")
    with pytest.raises(ValueError, match="CGS"):
        load(tmp_path, "disk")


def test_anonymous_scalars(tmp_path):
    """Reject three passive scalars without the DTypeFront3D radiation layout."""
    plot(tmp_path)
    header = tmp_path / "Header"
    header.write_text(header.read_text().replace("radEnergy-Group2", "otherField"))
    with pytest.raises(ValueError, match="radEnergy-Group"):
        load(tmp_path, "dtype3d")
