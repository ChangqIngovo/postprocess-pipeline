"""FITS cubes must reproduce both independently rendered data products."""

import json

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS
from numpy.testing import assert_allclose, assert_array_equal
from speclite.filters import load_filter

from postprocess import inputs, plots, stars
from postprocess.__main__ import main


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """Place two sources at different positions, velocities, ages and temperatures."""
    monkeypatch.setattr(plots, "plot", lambda folder: None)  # figures tested separately
    source, cache = tmp_path / "sources.npz", tmp_path / "ssp.npz"
    np.savez(source, gas_x=[-0.24, 0.24], gas_z=[0.0, 0.0], gas_y=[0.0, 0.0],
             vy=[-35, 25], vz=[7, -15], size=[60, 90], temp=[1000, 10000],
             nhi=[0.1, 1.0], ne=[0.2, 0.05], nhii=[0.2, 0.05], gas_av=[1.1, 0.4],
             star_x=[-0.22, 0.2], star_z=[0, 0.01], star_y=[0, 0.05],
             star_Z=[0.01, 0.03], birth_mass=[1e4, 2e4], age=[10, 100], star_av=[0.4, 2])
    rng = np.random.default_rng(83)
    np.savez(cache, Z=[0.01, 0.03], age=[0, 1, 120], wave=np.linspace(3400, 25000, 401),
             sed=rng.uniform(0.2, 1, (2, 3, 401)))
    return ["observe", str(source), "--ssp", str(cache), "--pixel-pc", "25",
            "--beam", "1.2", "--sigma", "3", "--dv", "1.25"]


def test_products(scene, tmp_path, monkeypatch):
    """Read native WCS, fluxes, sky moments and checksums from the distributed format."""
    def forbid_rewrite(*args, **kwargs):
        """Reject the temporary whole-file copy that failed on Gadi."""
        pytest.fail("Extending a streamed cube must not rewrite the primary array")

    monkeypatch.setattr(fits.HDUList, "_flush_resize", forbid_rewrite)
    out = tmp_path / "all"
    assert main(scene + ["--bands", "all", "--cube", "--dust", "--ncores", "8", "--out", str(out)]) == 0
    meta = json.loads((out / "summary.json").read_text())["bands"]
    assert set(meta) == set(inputs.SPECTRAL)
    assert not (out / "xray_cube.fits").exists()
    for band in inputs.SPECTRAL:
        path = out / f"{band}_cube.fits"
        with fits.open(path) as f, fits.open(out / f"{band}.fits") as original:
            f.verify("exception")
            for hdu in f:
                assert hdu.verify_checksum() == 1
                assert hdu.verify_datasum() == 1
            h = f[0].header
            data = f[0].data.astype(float)
            image = original[0].data
            assert data.shape[1:] == image.shape
            assert list(data.shape) == meta[band]["cube"]["shape"]
            assert path.stat().st_size == meta[band]["cube"]["bytes"]
            assert h["BUNIT"] == original["SPECTRUM"].header["TUNIT2"]
            assert h["DUST"] == (band != "hi")
            spec = original["SPECTRUM"].data
            axis = spec.field(0)
            assert_array_equal(f["SPECTRUM"].data["FLUX"], spec["FLUX"])
            assert_allclose(data.sum(axis=(1, 2)), spec["FLUX"], rtol=1e-6, atol=max(spec["FLUX"]) * 1e-12)
            wcs = WCS(h, fobj=f)
            x, y, coord = wcs.pixel_to_world_values(0, 0, np.arange(len(axis)))
            assert_allclose(x, original[0].header["CRVAL1"])
            assert_allclose(y, original[0].header["CRVAL2"])
            unit = u.Unit(wcs.wcs.cunit[2])
            if band in stars.FILTERS:
                assert h["CTYPE3"] == "WAVE-TAB"
                assert_allclose((coord * unit).to_value(u.AA), axis)
                filt = load_filter(stars.FILTERS[band])
                jy = 3631 * filt.get_ab_maggies(data, axis, axis=0)  # Hogg et al. arXiv:astro-ph/0210394
                assert_allclose(jy, image, rtol=1e-6, atol=image.max() * 1e-12)
                continue

            assert_allclose((coord * unit).to_value(u.km/u.s), axis)
            assert_allclose(data.sum(axis=0) * h["DV"], image, rtol=1e-6, atol=image.max() * 1e-12)
            m0, m1, m2 = (f[f"MOMENT{i}"].data for i in range(3))
            assert_allclose(m0, image, rtol=1e-6, atol=image.max() * 1e-12)
            valid = m0 > 0
            assert np.isnan(m1[~valid]).all() and np.isnan(m2[~valid]).all()
            mean = np.average(axis[:, None] * np.ones_like(data[:, valid]), axis=0, weights=data[:, valid])
            variance = np.average((axis[:, None] - mean)**2, axis=0, weights=data[:, valid])
            assert_allclose(m1[valid], mean, atol=1e-10)
            assert_allclose(m2[valid], np.sqrt(variance), atol=1e-10)
            assert_allclose([np.nanmin(m1), np.nanmax(m1)], [-35, 25], atol=1e-5)


def test_ha_vacuum_scale(scene, tmp_path):
    """An external rest standard must survive FITS VELO -> WAVE -> VELO."""
    out = tmp_path / "ha_wcs"
    assert main(scene + ["--bands", "ha", "--cube", "ha", "--dust", "--out", str(out)]) == 0
    for name in ("ha.fits", "ha_cube.fits"):
        header = fits.getheader(out / name)
        assert_allclose(header["RESTWAV"] * 1e10, 6564.614, rtol=1e-12)
        assert_allclose(299792458.0e10 / header["RESTFRQ"], 6564.614, rtol=1e-12)
    w = WCS(header)
    # v=0 may be an edge, so use a continuous (zero-based) pixel coordinate.
    zero = header["CRPIX3"] - 1 - header["CRVAL3"] / header["CDELT3"]
    k = zero + np.array([-5.0, 0.0, 5.0])
    w.wcs.sptr("WAVE-???", i=2)
    wave = w.pixel_to_world_values(0.0, 0.0, k)[2]
    lam = (wave * u.Unit(w.wcs.cunit[2])).to_value(u.AA)
    assert_allclose(lam[1], 6564.614, atol=1e-8, rtol=0)
    v = 299792.458 * (lam**2 - 6564.614**2) / (lam**2 + 6564.614**2)
    assert_allclose(v, (k - zero) * header["CDELT3"], atol=1e-7, rtol=0)


def test_selection(scene, tmp_path):
    """Only requested bands receive cubes and other views keep their velocity sign."""
    a, b = tmp_path / "a", tmp_path / "b"
    args = scene + ["--bands", "hi", "ha", "g", "--cube", "hi", "g", "-i", "0", "45", "90"]
    assert main(args + ["--out", str(a)]) == 0
    assert main(args + ["--out", str(b), "--ncores", "32"]) == 0
    for angle in ["i0", "i45", "i90"]:
        folder = b / angle
        assert (folder / "ha.fits").exists() and not (folder / "ha_cube.fits").exists()
        for band in ("hi", "g"):
            name = f"{band}_cube.fits"
            assert_array_equal(fits.getdata(a / angle / name), fits.getdata(folder / name))
    v = fits.getdata(b / "i0/hi_cube.fits", "MOMENT1")
    assert_allclose([np.nanmin(v), np.nanmax(v)], [-15, 7], atol=1e-5)


def test_no_signal(tmp_path, monkeypatch):
    """Without BC03, gas-only dark pixels have zero flux and no measured velocity."""
    monkeypatch.setattr(plots, "plot", lambda folder: None)
    src, out = tmp_path / "cold.npz", tmp_path / "out"
    np.savez(src, gas_x=[1], gas_z=[1], vy=[0], size=[50], temp=[80], nhi=[0])
    assert main(["observe", str(src), "--bands", "hi", "--cube", "--pixel-pc", "10",
                 "--ssp", str(tmp_path / "none.npz"), "--out", str(out)]) == 0
    with fits.open(out / "hi_cube.fits") as f:
        assert not f[0].data.any() and not f["MOMENT0"].data.any()
        for n in (1, 2):
            assert np.isnan(f[f"MOMENT{n}"].data).all()


def test_bad_request(scene, tmp_path, capsys):
    """Reject cubes of unobserved bands before writing products."""
    out = tmp_path / "out"
    assert main(scene + ["--bands", "hi", "--cube", "ha", "--out", str(out)]) == 2
    assert "subset" in capsys.readouterr().err
    assert not out.exists()


def test_incomplete(scene, tmp_path, monkeypatch, capsys):
    """A failed partial cube must not publish a plausible observation."""
    from postprocess import ppv

    monkeypatch.setattr(ppv, "blocks", lambda *args: iter(()))
    out = tmp_path / "out"
    assert main(scene + ["--bands", "hi", "--hi-model", "thin", "--cube", "--out", str(out)]) == 2
    assert "incomplete cube" in capsys.readouterr().err
    assert not out.exists()


def test_short_write(scene, tmp_path, monkeypatch, capsys):
    """Keep write failures actionable even after the partial files are cleaned up."""
    def fail(stream, data):
        """Simulate a storage failure without exhausting the test filesystem."""
        raise OSError("23253120 requested and 0 written")

    monkeypatch.setattr(fits.StreamingHDU, "write", fail)
    out = tmp_path / "out"
    assert main(scene + ["--bands", "hi", "--cube", "-i", "0", "--out", str(out)]) == 2
    err = capsys.readouterr().err
    for detail in ("0 deg", "hi_cube.fits", "streaming channels", "23253120 requested and 0 written"):
        assert detail in err
    assert not out.exists()
