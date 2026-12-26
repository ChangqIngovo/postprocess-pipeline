"""Replot existing observations without a snapshot, SSP cache or H I requirement."""

from pathlib import Path
from shutil import copyfile

import pytest
from astropy.io import fits

from postprocess.__main__ import main

SAMPLE = Path(__file__).parents[1] / "examples" / "data"


def check_figure(folder, name):
    """Each figure is a PNG only."""
    assert (folder / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert not list(folder.rglob("*.pdf"))


def test_optical_views(tmp_path):
    """An optical-only run should yield colours and comparisons with no H I file."""
    originals = {}
    for angle in (0, 90):
        folder = tmp_path / f"i{angle}"
        folder.mkdir()
        for band in "gri":
            path = folder / f"{band}.fits"
            with fits.open(SAMPLE / f"i90_{path.name}") as hdus:
                if angle == 0:
                    hdus[0].header.update(INCLIN=0.0, LOS="+z", LOSY=0.0, LOSZ=1.0, CTYPE2="SKYH")
                hdus.writeto(path, checksum=True)
            originals[path] = path.read_bytes()

    assert main(["plot", str(tmp_path)]) == 0
    for path, content in originals.items():
        assert path.read_bytes() == content
    for angle in (0, 90):
        folder = tmp_path / f"i{angle}"
        assert not list(folder.glob("*.png"))
        for name in ("g-r", "r-i"):
            assert fits.getval(folder / f"{name}.fits", "INCLIN") == angle
    check_figure(tmp_path, "optical")
    check_figure(tmp_path, "spectrum")
    assert not (tmp_path / "nir_xray_radio.png").exists()
    assert len((tmp_path / "colours.csv").read_text().splitlines()) >= 3


def test_single_line(tmp_path):
    """A single gas line requires neither optical fluxes nor inclination folders."""
    copyfile(SAMPLE / "i90_ha.fits", tmp_path / "ha.fits")
    assert main(["plot", str(tmp_path)]) == 0
    check_figure(tmp_path, "spectrum")
    check_figure(tmp_path, "optical")
    assert not (tmp_path / "nir_xray_radio.png").exists()
    assert (tmp_path / "ha.fits").read_bytes() == (SAMPLE / "i90_ha.fits").read_bytes()


@pytest.mark.parametrize("subdir", [".", "missing"])
def test_no_maps(tmp_path, capsys, subdir):
    """Empty and missing folders should give a warning without creating output."""
    assert main(["plot", str(tmp_path / subdir)]) == 2
    err = capsys.readouterr().err
    assert "WARNING" in err and "invalid choice" not in err
    assert not list(tmp_path.iterdir())
