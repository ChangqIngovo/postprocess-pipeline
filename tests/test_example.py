"""End-to-end checks on the flat example, using a small gas-only input."""

import json
import sys

import numpy as np
import pytest
from astropy.io import fits

from examples import run
from postprocess.__main__ import main


@pytest.mark.parametrize("angles", [["90"], ["0", "37.5", "90"]])
def test_example(tmp_path, monkeypatch, angles):
    """The runner must keep all products for every inclination in two folders."""
    data = tmp_path / "data"
    data.mkdir()
    # A pre-existing generic spiral cache must never be mistaken for the Milky Way.
    (data / "disc100-s42.npz").write_bytes(b"old generic disc")
    np.savez(data / "mw100-s42.npz", model=["milky-way-v1"], gas_x=[0.], gas_y=[0.], gas_z=[0.], size=[100.],
             vy=[15.], vz=[-5.], nhi=[1.], nhii=[1.], ne=[1.], temp=[1e4], gas_av=[0.],
             av_per_pc=[0.], xray_emissivity=[1.e-28])
    argv = ["run.py", "--root", str(tmp_path), "--tag", "42", "-i", *angles,
            "--bands", "hi", "ha", "xray", "--cube", "hi"]
    monkeypatch.setattr(sys, "argv", argv)
    assert run.run() == 0
    png = tmp_path / "png"
    assert set(tmp_path.iterdir()) == {data, png}
    assert all(p.is_file() for p in data.iterdir())
    assert not list(data.glob("*.png"))
    assert {p.name for p in png.iterdir()} == {"42_optical.png", "42_spectrum.png",
                                               "42_nir_xray_radio.png"}
    assert not list(tmp_path.rglob("*.pdf"))
    for angle in angles:
        label = f"42_i{angle}_"
        summary = json.loads((data / (label + "summary.json")).read_text())
        assert summary["settings"]["out"] == str(data)
        assert summary["settings"]["target"] == "Milky Way (mock)"
        assert summary["settings"]["model"] == "milky-way-v1"
        cube = summary["bands"]["hi"]["cube"]["file"]
        assert cube == label + "hi_cube.fits" and (data / cube).is_file()
        assert fits.getval(data / (label + "xray.fits"), "INCLIN") == float(angle)
    # Existing data must survive a duplicate run. Replotting works without the input.
    with pytest.raises(SystemExit, match="2"):
        run.run()
    (data / "mw100-s42.npz").unlink()
    (png / "42_spectrum.png").unlink()
    (data / "43_i45_hi.fits").write_bytes(b"unrelated job")
    assert main(["plot", str(tmp_path), "--tag", "42"]) == 0
    assert (png / "42_spectrum.png").read_bytes().startswith(b"\x89PNG")
    assert main(["plot", str(tmp_path), "--tag", "44"]) == 2
