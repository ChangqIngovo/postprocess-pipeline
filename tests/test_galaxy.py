"""Check the physical scale and mass budgets of the full-disc example."""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from matplotlib.figure import Figure
from numpy.testing import assert_allclose

from postprocess import demo, inputs, lines, maps
from postprocess.__main__ import main
from postprocess.lines import MH, MSUN, PC


def test_full_disc():
    """Refining the whole disc preserves its dimensions, H I mass and stellar birth masses."""
    data = demo.galaxy()
    shape = (336, 336, 42)
    assert data["size"].size == np.prod(shape)
    assert np.all(data["size"] == 100)
    outside = np.hypot(data["gas_x"], data["gas_y"]) >= 16
    assert not np.any(data["nhi"][outside]) and not np.any(data["nhii"][outside])
    assert np.isfinite(data["temp"]).all()
    for axis, name in enumerate(("gas_x", "gas_y", "gas_z")):
        centres = (np.arange(shape[axis]) - (shape[axis] - 1) / 2) * 0.1  # kpc
        field = np.moveaxis(data[name].reshape(shape), axis, 0)
        assert np.all(field == centres.astype("f4")[:, None, None])
    mass = data["nhi"].sum(dtype=float) * (100 * PC)**3 * MH / MSUN  # neutral H mass in Msun
    assert_allclose(mass, 5.55e9, rtol=1e-7)
    assert data["model"].item() == "milky-way-v1"
    births = data["birth_mass"].astype(float)
    assert_allclose(births.sum() * (1 - demo.RETURN), 5.43e10, rtol=1e-7)
    assert_allclose(births[data["age"] < 100].sum() / 1e8, 1.65, rtol=1e-7)


def test_bar_and_discs():
    """Verify the bar extent and orientation and distinguish both scale heights."""
    data = demo.galaxy(cell_pc=300)
    thin, thick, bar, young = np.split(np.arange(data["age"].size), [11000, 15000, 18000])
    assert np.mean(abs(data["star_z"][thick])) > 1.8 * np.mean(abs(data["star_z"][thin]))
    assert np.max(data["age"][young]) < 100
    x, y = data["star_x"][bar], -data["star_y"][bar]
    angle = np.arctan2(2 * np.sum(x*y), np.sum(x*x - y*y)) / 2  # major axis via second moments
    assert_allclose(np.rad2deg(angle), 30, atol=1.5)
    u = x * np.cos(demo.BAR) + y * np.sin(demo.BAR)
    v = -x * np.sin(demo.BAR) + y * np.cos(demo.BAR)
    assert 4.65 < np.max(abs(u)) < 5
    assert np.max((u/5)**2 + (v/1.25)**2) <= 1
    assert_allclose(data["birth_mass"][bar].sum(dtype=float) * (1-demo.RETURN), 9.23e9, rtol=1e-7)


def test_rotation_and_spur():
    """Check the solar-circle speed, outer decline and Local arm position."""
    assert_allclose(demo.rotation([0, 8.15, 16]), [0, 236, 225.70])
    beta = np.deg2rad(9)
    assert demo.arms(8.26, beta) > 0.69
    assert demo.arms(8.26, beta) > demo.arms(8.26, beta + np.pi) + 0.65
    assert demo.arms(5, np.deg2rad(30)) == pytest.approx(1.0)


def test_intrinsic_ha():
    """Recover the input SFR from the dust-free H-alpha calibration."""
    data = demo.galaxy(cell_pc=300)
    luminosity = lines.flux(data, "ha", 10).sum() * 4 * np.pi * (1e7 * PC)**2
    assert_allclose(luminosity / 10**41.27, 1.65, rtol=1e-7)  # Kennicutt & Evans, Table 1


def test_earth_marker():
    """Only the two requested Milky Way RGB panels carry a solar-position marker."""
    folder = Path(__file__).parents[1] / "examples" / "data"
    for angle, band, mock, marked in [(0, "rgb", True, True), (90, "rgb", True, True),
                                      (45, "rgb", True, False), (90, "g", True, False),
                                      (0, "rgb", False, False)]:
        view = maps.read(folder, f"i{angle}_")
        if not mock:
            view.model = ""
        ax = Figure().subplots()
        maps.draw(ax, view, band, np.zeros((2, 2, 3)), view.extent, None, None, "1")
        labels = [t.xy for t in ax.texts if t.get_text() == "Earth"]
        assert labels == ([(8.15, 0)] if marked else [])


def test_unknown_resolution():
    """Reject unsupported widths before allocating a large grid."""
    with pytest.raises(ValueError, match="100 or 300"):
        demo.galaxy(cell_pc=1)


def test_default_example(tmp_path, monkeypatch):
    """Exercise the CLI defaults without saving the full snapshot twice."""
    calls = []

    def record(seed, cell_pc):
        """Replace the expensive generator with a single cell for this argument check."""
        calls.append((seed, cell_pc))
        return dict(size=np.array([cell_pc]))

    target = tmp_path / "spiral.npz"
    monkeypatch.setattr(demo, "galaxy", record)
    assert main(["demo", str(target)]) == 0
    assert calls == [(42, 100)]
    assert inputs.read(target)["size"].item() == 100


@pytest.mark.parametrize("band", ["hi", "ha"])
def test_example_cubes(band):
    """The published cubes and images must cover the same edge-on full disc."""
    root = Path(__file__).parents[1] / "examples" / "data"
    with fits.open(root / f"i90_{band}_cube.fits") as f:
        for hdu in f:
            assert hdu.verify_checksum() == 1
        h = f[0].header
        assert_allclose([h["DXMINPC"], h["PIXPC"], h["PSFSEC"], h["INCLIN"]], [100, 100, 5, 90])
        assert h["OBJECT"] == "Milky Way (mock)" and h["MODEL"] == demo.MODEL
        assert h["NAXIS1"] * h["CDELT1"] >= 33.6  # kpc, including beam padding
        image = fits.getdata(root / f"i90_{band}.fits")
        flux = f[0].data.sum(axis=0, dtype=float) * h["DV"]  # channel integral
        assert_allclose(flux, image, rtol=1e-6, atol=1e-12 * image.max())
        if band == "hi":
            v = f["SPECTRUM"].data["VELOCITY"]
            spec = f["SPECTRUM"].data["FLUX"]
            peaks = [v[side][spec[side].argmax()] for side in (v < 0, v > 0)]
            assert 210 < -peaks[0] < 240 and 210 < peaks[1] < 240
            assert abs(sum(peaks)) <= 2*h["DV"]
