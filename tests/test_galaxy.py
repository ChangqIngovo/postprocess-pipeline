"""Check the physical scale and mass budgets of the full-disc example."""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from numpy.testing import assert_allclose

from postprocess import demo, inputs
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
    assert_allclose(mass, 5e9, rtol=1e-7)
    old, young = np.split(data["birth_mass"], [162000])
    assert young.size == 27000
    assert_allclose([old.sum(dtype=float), young.sum(dtype=float)], [4.98e10, 2e8], rtol=1e-7)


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
    root = Path(__file__).parents[1] / "examples"
    with fits.open(root / "cubes" / f"{band}_cube.fits") as f:
        for hdu in f:
            assert hdu.verify_checksum() == 1
        h = f[0].header
        assert_allclose([h["DXMINPC"], h["PIXPC"], h["PSFSEC"], h["INCLIN"]], [100, 100, 5, 90])
        assert h["NAXIS1"] * h["CDELT1"] >= 33.6  # kpc, including beam padding
        image = fits.getdata(root / "observation" / f"{band}.fits")
        flux = f[0].data.sum(axis=0, dtype=float) * h["DV"]  # channel integral
        assert_allclose(flux, image, rtol=1e-6, atol=1e-12 * image.max())
        if band == "hi":
            v = f["SPECTRUM"].data["VELOCITY"]
            spec = f["SPECTRUM"].data["FLUX"]
            peaks = [v[side][spec[side].argmax()] for side in (v < 0, v > 0)]
            assert_allclose(peaks, [-202.5, 202.5], atol=h["DV"])
