"""Analytic checks for AB colours, hue and FITS registration."""

from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from astropy.io import fits
from numpy.testing import assert_allclose

from postprocess.photometry import colour, integrated, rgb, write_colours

SAMPLE = Path(__file__).parents[1] / "examples" / "data"


def test_colour():
    """One decade of flux ratio is 2.5 mag. Invalid pixels have no colour."""
    result = colour([1, 10, 1, 0, -1, np.nan, 1], [1, 1, 10, 1, 2, 1, np.inf])
    assert_allclose(result[:3], [0, -2.5, 2.5])
    assert np.isnan(result[3:]).all()
    assert integrated([10, 0], [0.5, 0.5]) == pytest.approx(-2.5)
    assert integrated([0, 0], [1, 1]) is None
    with pytest.raises(ValueError):
        colour([1], [1, 2])


def test_rgb():
    """Check colour ratios above saturation, below it, and on empty sky."""
    g = np.array([[0.0, 0.01, 10, np.nan]])
    result = rgb(g, 2 * g, 4 * g, stretch=1)
    assert result.shape == (1, 4, 3)
    assert_allclose(result[0, [0, 3]], 0)
    assert_allclose(result[0, 2], [1, 0.5, 0.25])
    assert_allclose(result[0, 1] / result[0, 1, 0], [1, 0.5, 0.25])
    assert 0 < result[0, 1, 0] < 1
    with pytest.raises(ValueError):
        rgb(g, g, g, stretch=0)


def test_products(tmp_path):
    """Partial selection, header integrity and repeated rendering of a real example."""
    for band in "gri":
        copyfile(SAMPLE / f"i90_{band}.fits", tmp_path / f"{band}.fits")
    assert not write_colours(tmp_path, ["g", "i"])
    assert set(write_colours(tmp_path, ["g", "r"])) == {"g-r"}
    totals = write_colours(tmp_path, ["g", "r", "i"])
    assert set(totals) == {"g-r", "r-i"}
    for name, total in totals.items():
        data, hdr = fits.getdata(tmp_path / f"{name}.fits", header=True)
        blue, red = name.split("-")
        a, h = fits.getdata(SAMPLE / f"i90_{blue}.fits", header=True)
        b = fits.getdata(SAMPLE / f"i90_{red}.fits")
        assert_allclose(data, colour(a, b))
        assert hdr["BUNIT"] == "mag" and hdr["MAGSYS"] == "AB"
        assert hdr["COLINT"] == pytest.approx(total)
        assert total == pytest.approx(-2.5 * np.log10(a.sum() / b.sum()))  # Hogg Eq. 16
        for key in ("CRVAL1", "CRVAL2", "INCLIN", "PSFSEC", "DUST"):
            assert hdr[key] == h[key]
        with fits.open(tmp_path / f"{name}.fits") as hdus:
            assert len(hdus) == 1 and hdus[0].verify_checksum() == 1
    for name in ("g.fits", "r.fits", "i.fits"):
        assert (tmp_path / name).read_bytes() == (SAMPLE / f"i90_{name}").read_bytes()


@pytest.mark.parametrize("key", ["PSFSEC", "DUST", "CRVAL1", "INCLIN"])
def test_mismatch(tmp_path, key):
    """Do not divide maps with different physical meaning."""
    for band in "gr":
        copyfile(SAMPLE / f"i90_{band}.fits", tmp_path / f"{band}.fits")
    value = fits.getval(tmp_path / "g.fits", key)
    fits.setval(tmp_path / "r.fits", key, value=not value if key == "DUST" else value + 1)
    with pytest.raises(ValueError, match=key):
        write_colours(tmp_path, ["g", "r"])
    assert not (tmp_path / "g-r.fits").exists()
