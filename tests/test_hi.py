"""Independent 21 cm slab solutions and end-to-end transfer products."""

import json

import numpy as np
import pytest
from astropy.io import fits
from numpy.testing import assert_allclose
from scipy.integrate import quad, quad_vec
from scipy.special import ndtr

from postprocess import lines, plots
from postprocess.__main__ import main


@pytest.fixture
def observe(tmp_path, monkeypatch):
    """Run the CLI on a cell catalogue with positions and widths in pc."""
    monkeypatch.setattr(plots, "plot", lambda folder: None)
    source = tmp_path / "gas.npz"

    def run(name, cells, *args):
        out = tmp_path / name
        x, y, z, size, temp, nhi, v = np.array(cells, dtype=float).T
        np.savez(source, gas_x=x / 1000, gas_y=y / 1000, gas_z=z / 1000, size=size, temp=temp, nhi=nhi, vy=v, vz=v)
        assert main(["observe", str(source), "--bands", "hi", "--pixel-pc", "1", "--out", str(out), *args]) == 0
        return out

    return run


def product(folder):
    return json.loads((folder / "summary.json").read_text())["bands"]["hi"]


@pytest.mark.parametrize("peak", [1e-8, 0.1, 1.0, 10.0, 87.41, 1000.0])
def test_isothermal_column(observe, peak):
    """The ratio to the mass tracer is the integral of the saturated Gaussian."""
    temp = 42.0
    width = np.sqrt(lines.KB * temp / lines.MH) / 1e5
    density = peak * 1.823e18 * temp * np.sqrt(2 * np.pi) * width / lines.PC
    out = observe("slab", [[0, 0, 0, 1, temp, density, 0]], "--hi-background", "0")
    integral = quad(lambda x: -np.expm1(-peak * np.exp(-x * x / 2)), -10, 10, epsabs=1e-15)[0]
    result = product(out)
    assert_allclose(result["tau_max"], peak)
    assert_allclose(result["flux_ratio"], integral / (np.sqrt(2 * np.pi) * peak), rtol=2e-5)
    assert result["saturated_pixels"] == int(peak >= 1)


@pytest.mark.parametrize("instrument", [0.08, 5.0])
def test_cold_front(observe, instrument):
    """Apply the spectrometer to emergent light, after absorption in a 42 K column."""
    size = 2 * 4.9371e19 / lines.PC
    cells = [[0, 0, 0, size, 42, 100, 0]]
    out = observe("cold", cells, "--sigma", str(instrument), "--cube", "--beam", "0.1")
    thin = observe("mass", cells, "--hi-model", "thin")
    result = product(out)
    assert_allclose(result["thin_flux"], product(thin)["flux"])
    assert_allclose(result["tau_max"], 87.409375, rtol=1e-6)
    assert_allclose(result["flux_ratio"], 0.026918205, rtol=2e-6)
    with fits.open(out / "hi.fits") as hdus:
        h = hdus[0].header
        assert h["HIMODEL"] == "transfer" and h["TSPIN"] == "temp" and h["TBG"] == 2.725
        assert_allclose(hdus["TAUPEAK"].data.max(), result["tau_max"])
        assert all(hdu.verify_checksum() == 1 for hdu in hdus)
        spec = hdus["SPECTRUM"].data
        width = np.sqrt(lines.KB * 42 / lines.MH) / 1e5

        def profile(v):
            offset = spec["VELOCITY"] - v
            prob = ndtr((offset + 2.5) / instrument) - ndtr((offset - 2.5) / instrument)
            return -np.expm1(-h["TAUMAX"] * np.exp(-0.5 * (v / width) ** 2)) * prob

        channel = quad_vec(profile, -10, 10)[0]
        assert_allclose(spec["FLUX"] / spec["FLUX"].sum(), channel / channel.sum(), atol=2e-7)
        with fits.open(out / "hi_cube.fits") as ppv:
            assert ppv[0].header["HIMODEL"] == "transfer"
            assert_allclose(ppv["MOMENT0"].data, hdus[0].data, rtol=2e-6)
            assert_allclose(ppv[0].data.sum(axis=(1, 2), dtype=float), spec["FLUX"], rtol=2e-6)


def test_line_order(observe):
    """The near cold layer absorbs a warm background only at overlapping velocities."""
    cold = [0, -0.5, 0, 1, 42, 100, 0]
    warm = [0, 0.5, 0, 1, 500, 500, 0]
    front = observe("front", [cold, warm])
    shuffled = observe("shuffled", [warm, cold])
    back = observe("back", [cold[:1] + [0.5] + cold[2:], warm[:1] + [-0.5] + warm[2:]])
    offset = observe("offset", [cold, warm[:-1] + [30]])
    assert_allclose(product(front)["flux"], product(shuffled)["flux"], rtol=1e-13)
    assert product(front)["flux"] < product(back)["flux"] < product(offset)["flux"]
    assert product(offset)["tau_max"] < product(front)["tau_max"]

    def brightness(v):
        tb = 2.725
        for temp, density in [(500, 500), (42, 100)]:
            width = np.sqrt(lines.KB * temp / lines.MH) / 1e5
            phi = np.exp(-0.5 * (v / width) ** 2) / (np.sqrt(2 * np.pi) * width)
            tau = density * lines.PC * phi / (1.823e18 * temp)
            tb += (temp - tb) * -np.expm1(-tau)
        return tb - 2.725

    ratio = quad(brightness, -30, 30)[0] * 1.823e18 / (600 * lines.PC)
    assert_allclose(product(front)["flux_ratio"], ratio, rtol=1e-7)


def test_amr_covering_fraction(observe):
    """A fine foreground cell covers a quarter of a coarse cell, even in one pixel."""
    cloud = [0, 1, 0, 2, 1000, 600, 0]
    absorber = [-0.5, -0.5, -0.5, 1, 42, 300, 0]
    coarse = observe("coarse", [cloud, absorber], "--pixel-pc", "4")
    children = [[x, y, z, 1, *cloud[4:]] for x in (-0.5, 0.5) for y in (0.5, 1.5) for z in (-0.5, 0.5)]
    fine = observe("fine", [absorber, *children], "--pixel-pc", "0.5")
    for name in ("flux", "thin_flux", "tau_max"):
        assert_allclose(product(coarse)[name], product(fine)[name], rtol=1e-12)
    assert fits.getdata(coarse / "hi.fits").size == 1
    assert np.ptp(fits.getdata(fine / "hi.fits", "TAUPEAK")) > 0


def test_oblique_chord(observe):
    """At 45 degrees chord lengths in a cube are uniform from zero to sqrt(2) sides."""
    size = 2 * 4.9371e19 / lines.PC
    cells = [[0, 0, 0, size, 42, 100, 0]]
    args = ["--hi-background", "0", "-i", "45", "--pixel-pc", "40"]
    coarse = observe("coarse", cells, *args)
    fine = observe("fine", cells, *args, "--hi-rays", "64")

    def profile(x):
        tau = np.sqrt(2.0) * 87.409375 * np.exp(-x * x / 2)
        return 1 + np.expm1(-tau) / tau

    ratio = quad(profile, -10, 10)[0] / (np.sqrt(np.pi) * 87.409375)
    assert_allclose(product(coarse)["flux_ratio"], ratio, rtol=0.004)
    assert_allclose(product(fine)["flux_ratio"], ratio, rtol=0.0006)


@pytest.mark.parametrize("angle", [0, 1, 37.5, 45, 90])
def test_thin_limit(observe, angle):
    """Recover the optically thin image at all tilts, including partial pixels."""
    cells = [[0, 0, 0, 2, 200, 1e-9, 20], [1, 4, -1, 1, 20, 2e-9, -10]]
    args = ["-i", str(angle), "--hi-turbulence", "2", "--pixel-pc", "0.7", "--sigma", "1"]
    full = observe("transfer", cells, *args, "--hi-background", "0")
    thin = observe("thin", cells, *args, "--hi-model", "thin")
    a, b = (fits.getdata(p / "hi.fits") for p in (full, thin))
    assert_allclose(a, b, rtol=1e-8, atol=1e-12 * b.max())
    sa, sb = (fits.getdata(p / "hi.fits", "SPECTRUM")["FLUX"] for p in (full, thin))
    assert_allclose(sa, sb, atol=1e-8 * sb.max())


def test_spin_temperature(tmp_path):
    """A background hotter than the spin temperature produces signed absorption."""
    source, out = tmp_path / "gas.npz", tmp_path / "absorption"
    np.savez(source, gas_x=[0], gas_y=[0], gas_z=[0], size=[1], temp=[250], vy=[0], nhi=[100], spin_temp=[50])
    args = ["observe", str(source), "--bands", "hi", "--pixel-pc", "1", "--hi-background", "80"]
    assert main([*args, "--cube", "--out", str(out)]) == 0
    assert (out / "nir_xray_radio.png").exists()
    with fits.open(out / "hi_cube.fits") as hdus:
        assert hdus[0].header["TSPIN"] == "spin_temp"
        assert hdus["MOMENT0"].data.item() < 0
        assert np.isnan(hdus["MOMENT1"].data).all() and np.isnan(hdus["MOMENT2"].data).all()
    equal = tmp_path / "equal"
    assert main([*args, "--spin-temp", "80", "--out", str(equal)]) == 0
    assert product(equal)["flux"] == 0


def test_signed_aperture(tmp_path, monkeypatch):
    """Equal opacities with contrasts -50, -25 and +75 K cancel in the aperture."""
    monkeypatch.setattr(plots, "plot", lambda folder: None)
    path, out = tmp_path / "gas.npz", tmp_path / "signed"
    spin = np.array([50, 75, 175])
    np.savez(
        path,
        gas_x=[-0.001, 0, 0.001],
        gas_y=np.zeros(3),
        gas_z=np.zeros(3),
        vy=np.zeros(3),
        size=np.ones(3),
        temp=np.full(3, 200),
        nhi=2 * spin,
        spin_temp=spin,
    )
    assert (
        main(
            [
                "observe",
                str(path),
                "--bands",
                "hi",
                "--cube",
                "--hi-background",
                "100",
                "--pixel-pc",
                "1",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    with fits.open(out / "hi_cube.fits") as hdus:
        m0 = hdus["MOMENT0"].data.ravel()
        assert m0[0] < m0[1] < 0 < m0[2]
        assert abs(m0.sum()) < 1e-7 * abs(m0).sum()
        assert np.isnan(hdus["MOMENT1"].data[0, :2]).all()
        assert np.isfinite(hdus["MOMENT1"].data[0, 2])


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_saturation_mask(tmp_path, monkeypatch, dtype):
    """Roundoff between neighbouring cell faces must not spread peak opacity."""
    monkeypatch.setattr(plots, "plot", lambda folder: None)
    path, out = tmp_path / "gas.npz", tmp_path / "mask"
    coord = ((np.arange(10) - 4.5) * 0.00096).astype(dtype)
    x, z = np.meshgrid(coord, coord)
    np.savez(
        path,
        gas_x=x.ravel(),
        gas_z=z.ravel(),
        gas_y=np.zeros(100),
        vy=np.zeros(100),
        temp=np.full(100, 42.0),
        size=np.full(100, 0.96, dtype=dtype),
        nhi=1 + 100 * np.eye(10).ravel(),
    )
    assert main(["observe", str(path), "--bands", "hi", "--pixel-pc", "0.96", "--out", str(out)]) == 0
    assert product(out)["saturated_pixels"] == 10
    np.testing.assert_array_equal(fits.getdata(out / "hi.fits", "TAUPEAK") >= 1, np.eye(10, dtype=bool))


def test_missing_depth(tmp_path, capsys):
    """Only the explicit transfer calculation requires a distance along the ray."""
    path = tmp_path / "gas.npz"
    np.savez(path, gas_x=[0], gas_z=[0], size=[1], temp=[100], vy=[0], nhi=[1])
    assert main(["check", str(path), "--hi-model", "transfer"]) == 2
    assert "missing gas_y" in capsys.readouterr().out
    assert main(["check", str(path), "--hi-model", "thin"]) == 0
