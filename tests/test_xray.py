"""Test the energy band and validate its spatial and physical normalisation."""

import numpy as np
import pytest
from astropy.io import fits
from numpy.testing import assert_allclose
from scipy.integrate import quad

from postprocess import lines
from postprocess.__main__ import main


def test_freefree():
    """Compare the analytic energy integral against numerical quadrature."""
    temp = 5e6
    kt = 8.617333262145e-8 * temp  # kT in keV
    fraction = quad(lambda e: np.exp(-e / kt) / kt, 0.5, 2.0)[0]  # Katz & Waxman, A1
    expected = 1.426e-27 * np.sqrt(temp) * 0.2 * 0.4 * fraction  # g_ff = 1
    assert_allclose(lines.freefree(temp, 0.2, 0.4), expected, rtol=1e-10, atol=0)


def test_thermal_map(tmp_path):
    """Only the hot cell contributes. Neither velocity nor foreground dust is needed."""
    path, out = tmp_path / "gas.npz", tmp_path / "images"
    np.savez(path, gas_x=[0, 2], gas_y=[0, 3], gas_z=[0, 1], size=[100, 100],
             ne=[0.25, 1], nhii=[0.3, 1], temp=[5e6, 1e4])
    args = ["observe", str(path), "--bands", "xray", "--out", str(out), "-i", "0", "45", "90"]
    assert main(args + ["--cube", "xray"]) == 2
    assert not out.exists()
    assert main(args + ["--dust"]) == 0
    assert [p.name for p in out.glob("*.png")] == ["nir_xray_radio.png"]
    area = 4 * np.pi * (10e6 * lines.PC) ** 2  # geometric dilution at 10 Mpc
    expected = lines.freefree(5e6, 0.25, 0.3) * (100 * lines.PC)**3 / area  # erg/s/cm²
    for view in ("i0", "i45", "i90"):
        with fits.open(out / view / "xray.fits") as hdus:
            assert len(hdus) == 1 and hdus[0].verify_checksum() == 1
            h = hdus[0].header
            assert (h["EMIN"], h["EMAX"], h["DUST"]) == (0.5, 2.0, False)
            assert h["BUNIT"] == "erg s-1 cm-2"
            assert_allclose(hdus[0].data.sum(), expected, rtol=1e-8, atol=0)


@pytest.mark.parametrize("fields", [dict(temp=[1e4], ne=[1], nhii=[1]), dict(xray_emissivity=[-1.])])
def test_reject(tmp_path, fields, capsys):
    """Explicit X-ray requests require hot ions or valid band emissivities."""
    path, out = tmp_path / "gas.npz", tmp_path / "empty"
    np.savez(path, gas_x=[0], gas_z=[0], size=[100], **fields)
    assert main(["observe", str(path), "--bands", "xray", "--out", str(out)]) == 2
    assert "xray" in capsys.readouterr().err
    assert not out.exists()
