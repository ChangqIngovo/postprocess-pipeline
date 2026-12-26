"""Exercise the public commands, input failures and flux conservation on disk."""

from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from numpy.testing import assert_allclose
from speclite.filters import load_filter

from postprocess import demo, inputs, stars
from postprocess.__main__ import main

EXAMPLES = Path(__file__).parents[1] / "examples"


def integral(path):
    """Recover the flux from FITS without using the pipeline's map weights."""
    with fits.open(path) as f:
        im, h = f[0].data, f[0].header
        spec = f["SPECTRUM"].data
        for hdu in f:
            assert hdu.verify_checksum() == 1
        u.Unit(f[1].header["TUNIT2"], format="fits")
        if "VELOCITY" in spec.names:
            total = spec["FLUX"].sum() * h["DV"]  # channel-averaged density times width
        else:
            response = load_filter(stars.FILTERS[h["BAND"]])
            total = 3631 * response.get_ab_maggies(spec["FLUX"], spec["WAVELENGTH"])
            # Convert AB maggies to Jy, Hogg et al. arXiv:astro-ph/0210394, Eq. 4.
        assert_allclose(im.sum(), total, rtol=1e-8, atol=0)
        return total


def test_example():
    """The coarse fixture and the high-resolution observation share one H I mass."""
    folder = EXAMPLES / "data"
    data = inputs.read(folder / "mw300-s42.npz")
    for key, values in demo.galaxy(cell_pc=300).items():
        if key == "model":
            assert data[key].item() == values.item() == "milky-way-v1"
            continue
        atol = 0 if key == "xray_emissivity" else 1e-7  # emissivities are much smaller than 1e-7
        assert_allclose(data[key], values, rtol=1e-5, atol=atol)
    assert data["xray_emissivity"].max() > 0
    for band in inputs.SPECTRAL:
        total = integral(folder / f"i90_{band}.fits")
        if band == "hi":
            mass = 2.356e5 * 10**2 * total  # Jones et al. arXiv:1802.00053, Eq. 1
            assert_allclose(mass, 5.55e9, rtol=1e-7)


def test_observe(tmp_path):
    """Render all eight bands using a small independent template fixture, offline."""
    path, cache, out = tmp_path / "input.npz", tmp_path / "test.npz", tmp_path / "out"
    data = dict(gas_x=[1], gas_z=[0], size=[100], temp=[1e4], vy=[25], ne=[1],
                nhi=[0.1], nhii=[1], gas_av=[0.4], star_x=[1, 0], star_z=[0, 0],
                age=[0, 20], birth_mass=[1, 1], star_av=[1, 0.1])
    np.savez(path, **data)
    np.savez(cache, Z=[0.01, 0.03], age=[0, 1, 30], wave=np.linspace(3400, 25000, 217),
             sed=np.ones((2, 3, 217)))
    args = ["observe", str(path), "--bands", "hi", "ha", "visible", "nir", "--dust",
            "--stellar-z", "0.02", "--ssp", str(cache), "--out", str(out), "--beam", "1"]
    assert main(args) == 0
    for band in inputs.SPECTRAL:
        assert integral(out / f"{band}.fits") > 0
    assert {p.name for p in out.glob("*.png")} == {"spectrum.png", "optical.png", "nir_xray_radio.png"}
    assert not list(out.glob("*.pdf"))
    assert main(args) == 2  # refuse to overwrite earlier products


@pytest.fixture
def gas():
    """Minimal valid H I snapshot with no stars or ionised gas."""
    return dict(gas_x=[1], gas_z=[0], size=[100], temp=[7000], vy=[25], nhi=[1])


def test_auto(tmp_path, gas):
    """Explicit auto uses just the supported H I channel without any BC03 files."""
    file, out = tmp_path / "gas.npz", tmp_path / "out"
    np.savez(file, **gas)
    assert main(["check", str(file)]) == 0
    assert main(["observe", str(file), "--bands", "auto", "--out", str(out)]) == 0
    assert [p.name for p in out.glob("*.fits")] == ["hi.fits"]
    assert integral(out / "hi.fits") > 0


@pytest.mark.parametrize("args,change,message", [
    (["hi", "ha"], {}, "nhii"),
    (["hi", "g"], {}, "birth_mass"),
    (["all"], {}, "missing"),
    (["gibberish"], {}, "unknown band"),
    (["hi"], {"size": [0]}, "size"),
    (["hi"], {"nhi": [-0.1]}, "nhi"),
    (["hi"], {"vy": [np.nan]}, "vy"),
    (["hi"], {"gas_z": [0, 1]}, "gas_z"),
    (["hi", "--distance", "-1"], {}, "distance"),
    (["hi", "--dv", "0"], {}, "dv"),
    (["ha", "--dust"], {"nhii": [1], "ne": [1]}, "gas_av"),
    (["ha"], {"nhii": [1], "ne": [1], "temp": [1e6]}, "500"),
])
def test_reject(tmp_path, gas, args, change, message, capsys):
    """A single invalid band must stop the whole request before output."""
    file, out = tmp_path / "invalid.npz", tmp_path / "out"
    np.savez(file, **{**gas, **change})
    assert main(["observe", str(file), "--out", str(out), "--bands", *args]) == 2
    err = capsys.readouterr().err
    assert "WARNING" in err and message in err
    assert not out.exists()


def test_corrupt(tmp_path, capsys):
    """Corrupt input should not produce a traceback or a partial run."""
    path = tmp_path / "broken.npz"
    path.write_bytes(b"broken")
    assert main(["check", str(path)]) == 2
    assert "WARNING" in capsys.readouterr().err


def test_check_minimal():
    """An NPZ field check must work without observation or QUOKKA packages."""
    import subprocess
    import sys

    script = """
import sys
for name in ('astropy', 'scipy', 'dust_extinction', 'speclite', 'matplotlib', 'yt'):
    sys.modules[name] = None
from postprocess.__main__ import main
sys.exit(main(['check', 'examples/data/mw300-s42.npz', '--dust']))
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=EXAMPLES.parent,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("fields ready") == len(inputs.GROUPS)


def test_missing_dust(tmp_path, gas, monkeypatch, capsys):
    """The optional screen must affect only runs that request attenuation."""
    import sys

    monkeypatch.setitem(sys.modules, "dust_extinction.parameter_averages", None)
    monkeypatch.setitem(sys.modules, "speclite.filters", None)
    file, out = tmp_path / "gas.npz", tmp_path / "out"
    np.savez(file, **gas, ne=[1], nhii=[1], gas_av=[0.5])
    args = ["observe", str(file), "--bands", "hi", "ha", "--out", str(out)]
    assert main(args + ["--dust"]) == 2
    err = capsys.readouterr().err
    assert "WARNING" in err and "dust_extinction" in err and "pip install" in err
    assert not out.exists()
    assert main(args) == 0


def test_old_python(monkeypatch, capsys):
    """A Python 3.6 interpreter should give installation instructions first."""
    import sys

    monkeypatch.setattr(sys, "version_info", (3, 6, 8))
    assert main(["check", "examples/data/mw300-s42.npz"]) == 2
    assert "setup_gadi.sh" in capsys.readouterr().err
