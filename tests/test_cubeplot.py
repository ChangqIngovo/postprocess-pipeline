"""Gas kinematics and local sightlines in the per-view figure."""

import numpy as np
from astropy.io import fits
from matplotlib import rc_context

from postprocess import cubeplot, maps, plots


def test_positions():
    """Use the brightest row within a flux quantile, avoiding duplicate sightlines."""
    flux = np.array([[0, 2, 0, 0], [0, 0, 0, 5]])
    assert cubeplot._positions(flux) == [(0, 1), (1, 3)]
    assert cubeplot._positions(flux[:, :2]) == [(0, 1)]
    assert cubeplot._positions(flux * 0) == []


def test_moments(tmp_path):
    """Read a single line and an empty second line without modifying their input."""
    view = maps.View(tmp_path, ["hi", "ha"], 45, (-1, 3, -1, 1), 0.5)
    cubeplot.plot(view)
    assert not list(tmp_path.iterdir())  # no gas cubes for legacy runs
    cube = np.zeros((5, 2, 4), "f4")
    cube[1, 0, 1], cube[4, 1, 3] = 2, 5
    for band in ("hi", "ha"):
        primary = fits.PrimaryHDU(cube)
        primary.header.update(CRVAL3=0, CRPIX3=3, CDELT3=5, CUNIT3="km/s")
        m0 = cube.sum(axis=0) * 5  # integrated flux for five km/s channels
        m1 = np.where(m0 > 0, (cube.argmax(axis=0) - 2) * 5, np.nan)
        m2 = np.where(m0 > 0, 0, np.nan)  # both sources occupy one channel
        hdus = fits.HDUList([primary] + [fits.ImageHDU(a, name=f"MOMENT{i}")
                                        for i, a in enumerate((m0, m1, m2))])
        path = tmp_path / f"{band}_cube.fits"
        hdus.writeto(path)
        raw = path.read_bytes()
        with rc_context(plots.STYLE):
            cubeplot.plot(view)
        assert path.read_bytes() == raw
        for suffix, magic in (("pdf", b"%PDF-"), ("png", b"\x89PNG")):
            output = tmp_path / f"moments.{suffix}"
            assert output.read_bytes().startswith(magic)
            output.unlink()
        cube.fill(0)  # zero Hα with undefined velocity moments
