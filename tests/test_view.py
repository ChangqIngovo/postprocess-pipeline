"""Test inclined samples through the same public interface as Gadi jobs."""

import json

import numpy as np
import pytest
from astropy.io import fits
from numpy.testing import assert_allclose

from postprocess import inputs, view
from postprocess.__main__ import main


def source():
    """Place a compact source away from both axes with two distinct velocities."""
    return dict(gas_x=np.array([1.0]), gas_y=np.array([2.0]), gas_z=np.array([4.0]),
                size=np.array([100.0]), vy=np.array([80.0]), vz=np.array([-20.0]),
                temp=np.array([1e4]), nhi=np.array([1.0]), ne=np.array([0.2]),
                nhii=np.array([0.2]))


def test_transform():
    """The same rotation must apply to gas, stellar centres and velocity."""
    data = source()
    data.update({f"star_{k}": data[f"gas_{k}"] for k in "xyz"})
    for angle in [0, 30, 45, 90, 21.25]:
        result = view.project(data, angle, True, True)
        s, c = np.sin(np.radians(angle)), np.cos(np.radians(angle))
        height = 4 * s - 2 * c  # sky projection of (1,2,4)
        assert_allclose(result["gas_z"], height)
        assert_allclose(result["star_z"], height)
        assert_allclose(result["vy"], 80 * s - 20 * c)  # signed projection onto the LOS
    assert_allclose(data["gas_z"], 4)
    assert_allclose(data["vy"], 80)


def test_batch(tmp_path):
    """Check FITS coordinates, velocity centroids and conservation at three tilts."""
    file, out = tmp_path / "cell.npz", tmp_path / "views"
    np.savez(file, **source())
    assert main(["observe", str(file), "--bands", "hi", "ha", "--hi-model", "thin", "--dv", "1",
                 "--inclination", "90", "0", "37.5", "--out", str(out)]) == 0
    totals = []
    for angle in (0, 37.5, 90):
        target = out / f"i{angle}"
        meta = json.loads((target / "summary.json").read_text())
        assert meta["settings"]["inclination"] == angle
        with fits.open(target / "hi.fits") as f:
            h, im, spectrum = f[0].header, f[0].data, f[1].data
            assert h["INCLIN"] == angle
            s, c = view.direction(angle)
            assert_allclose([h["LOSY"], h["LOSZ"]], [s, c])
            height = h["CRVAL2"] + (im.shape[0] - 1) * h["CDELT2"] / 2  # centre of field
            assert_allclose(height, 4 * s - 2 * c, atol=1e-12)
            v = np.average(spectrum["VELOCITY"], weights=spectrum["FLUX"])
            assert_allclose(v, 80 * s - 20 * c, atol=1e-8)
            assert_allclose(im.sum(), spectrum["FLUX"].sum() * h["DV"], rtol=1e-10)
            totals.append([im.sum(), fits.getdata(target / "ha.fits").sum()])
    assert_allclose(totals[0], totals[1], rtol=1e-10)
    assert_allclose(totals[0], totals[2], rtol=1e-10)


@pytest.mark.parametrize("value", ["-1", "91", "nan", "inf", "bad"])
def test_invalid(tmp_path, value, capsys):
    """Invalid inclinations fail for both check and observe."""
    file, out = tmp_path / "cell.npz", tmp_path / "out"
    np.savez(file, **source())
    args = [str(file), "--inclination", value]
    assert main(["check", *args]) == 2
    assert main(["observe", *args, "--bands", "hi", "--out", str(out)]) == 2
    assert "WARNING" in capsys.readouterr().err
    assert not out.exists()


def test_components(tmp_path, capsys):
    """A missing component matters only if it has a nonzero projection."""
    data = source()
    del data["vz"]
    assert not inputs.assess(data)["hi"]
    assert "vz" in inputs.assess(data, inclination=45)["hi"]
    file, out = tmp_path / "cell.npz", tmp_path / "out"
    np.savez(file, **data)
    assert main(["observe", str(file), "-i", "90", "0", "--bands", "hi", "--out", str(out)]) == 2
    assert "vz" in capsys.readouterr().err and not out.exists()
    face = source()
    del face["vy"], face["gas_z"]
    assert not inputs.assess(face, inclination=0)["hi"]
    assert_allclose(view.project(face, 0, True, False)["vy"], -20)


def test_screen_angle():
    """Never reuse a fixed foreground screen at another orientation."""
    data = source()
    data["gas_av"] = np.array([1.0])
    assert not inputs.assess(data, dust=True)["ha"]
    assert "av_inclination" in inputs.assess(data, dust=True, inclination=30)["ha"]
    data["av_inclination"] = np.array(30)
    assert not inputs.assess(data, dust=True, inclination=30)["ha"]
    assert inputs.assess(data, dust=True)["ha"]
    assert not inputs.assess(data, dust=True)["hi"]


def test_dust_tracks_view(tmp_path):
    """A star near the lower z face sees less foreground dust face-on."""
    file, cache, out = tmp_path / "dust.npz", tmp_path / "ssp.npz", tmp_path / "out"
    np.savez(file, gas_x=[0.], gas_y=[0.], gas_z=[0.], size=[1000.], av_per_pc=[0.001],
             star_x=[0.], star_y=[0.25], star_z=[-0.25], star_Z=[0.01], birth_mass=[1], age=[1])
    np.savez(cache, Z=[0.001, 0.02], age=[0., 10.], wave=np.linspace(3400, 25000, 217),
             sed=np.ones((2, 2, 217)))
    args = ["observe", str(file), "--bands", "g", "--ssp", str(cache), "-i", "0", "90"]
    assert main(args + ["--dust", "--out", str(out)]) == 0
    assert fits.getdata(out / "i0/g.fits").sum() > fits.getdata(out / "i90/g.fits").sum()
    clear = tmp_path / "clear"
    assert main(args + ["--out", str(clear)]) == 0
    for angle in ("i0", "i90"):
        spectrum = fits.getdata(clear / angle / "g.fits", "SPECTRUM")
        assert_allclose(spectrum["FLUX"], fits.getdata(clear / "i0/g.fits", "SPECTRUM")["FLUX"])
