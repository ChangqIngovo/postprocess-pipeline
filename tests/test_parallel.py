"""Exercise the CPU budget and compare images and spectra across execution modes."""

import json
from pathlib import Path
from threading import Barrier, get_ident

import numpy as np
import pytest
from astropy.io import fits
from numpy.testing import assert_allclose, assert_array_equal

from postprocess import image, inputs, parallel, patch, plots
from postprocess.__main__ import main
from postprocess.lines import MH, MSUN, PC


def test_budget():
    """Start all 32 workers and verify output order despite concurrent completion."""
    start = Barrier(32, timeout=15)

    def task(i):
        """Wait until every position in the worker pool is occupied."""
        start.wait()
        return i, get_ident()

    result = list(parallel.map_batches(task, range(32), 32))
    assert [i for i, _ in result] == list(range(32))
    assert len({tid for _, tid in result}) == 32


@pytest.mark.parametrize("n", ["0", "-1", "33", "3.5"])
def test_invalid(n, tmp_path, capsys):
    """Reject invalid core counts before reading a potentially large input."""
    target = tmp_path / "out"
    argv = ["observe", "absent.npz", "--bands", "hi", "--out", str(target)]
    assert main([*argv, "--ncores", n]) == 2
    assert "--ncores" in capsys.readouterr().err
    assert not target.exists()


def test_patch():
    """Keep the optional cutout generator consistent with its H mass budget."""
    data = patch.patch()
    assert data["size"].size == 96 * 96 * 192
    assert_allclose(data["size"], 0.96)
    status = inputs.assess(data, dust=True, inclination=45)
    assert {key for key, issue in status.items() if issue} == {"xray"}
    assert inputs.choose(["all"], status) == inputs.SPECTRAL
    nh = data["nhi"].astype(float) + data["nhii"]  # neutral and ionised H nuclei
    mass = nh.sum() * (PC * patch.CELL_PC)**3 * MH / MSUN  # hydrogen mass in solar masses
    assert_allclose(mass, 0.74 * 50 * (96 * patch.CELL_PC)**2, rtol=2e-7)


def test_split(tmp_path, monkeypatch):
    """Reassemble the gas grid and particle list without losing their original order."""
    monkeypatch.setattr(patch, "SHAPE", (12, 7, 11))
    directory = tmp_path / "sample"
    assert main(["demo", str(directory), "--model", "patch", "--parts", "3", "--cell-pc", "1"]) == 0
    data = inputs.read(directory)
    for name, values in patch.patch(cell_pc=1.0).items():
        assert_array_equal(data[name], values)
    part = directory / "part-0002-of-0003.npz"
    with pytest.raises(ValueError, match="sample directory"):
        inputs.read(part)
    part.unlink()
    with pytest.raises(ValueError, match="all numbered"):
        inputs.read(directory)


def test_image_parallel():
    """Compare multiple sparse batches to a single flux-conserving projection."""
    rng = np.random.default_rng(18)
    n = 75_001
    data = dict(gas_x=rng.normal(size=n), gas_z=rng.normal(size=n), size=rng.uniform(15, 100, n))
    weights = rng.random(n)
    edges = image.grid(data, True, False, 0.055, 0.12, 42)
    a = image.render(data, weights, True, edges, 0.12, 42)
    b = image.render(data, weights, True, edges, 0.12, 42, ncores=32)
    assert_array_equal(a, b)
    assert_allclose(b.sum(), weights.sum(), rtol=1e-12)


def test_cli_parallel(tmp_path, monkeypatch):
    """Compare every FITS array across four concurrent views and the serial reference."""
    monkeypatch.setattr(patch, "SHAPE", (12, 12, 16))
    monkeypatch.setattr(plots, "plot", lambda folder: None)  # plotting tested separately
    file, ssp = tmp_path / "patch.npz", tmp_path / "ssp.npz"
    assert main(["demo", str(file), "--model", "patch"]) == 0
    np.savez(ssp, Z=[0.01, 0.03], age=[0, 1, 14000], wave=np.linspace(3400, 25000, 217),
             sed=np.ones((2, 3, 217)))
    args = ["observe", str(file), "--bands", "all", "--ssp", str(ssp), "--dust",
            "--pixel-pc", "0.96", "-i", "0", "45", "75", "90"]
    a, b = tmp_path / "serial", tmp_path / "parallel"
    assert main(args + ["--out", str(a)]) == 0
    assert main(args + ["--out", str(b), "--ncores", "32"]) == 0
    for angle in ("i0", "i45", "i75", "i90"):
        config = json.loads((b / angle / "summary.json").read_text())["settings"]
        assert config["workers"] == 8 and config["ncores"] == 32
        assert not (b / angle / "xray.fits").exists()
        for band in inputs.SPECTRAL:
            path = Path(angle) / f"{band}.fits"
            with fits.open(a / path) as f, fits.open(b / path) as g:
                assert_array_equal(f[0].data, g[0].data)
                for column in f[1].columns.names:
                    assert_array_equal(f[1].data[column], g[1].data[column])
    hi, header = fits.getdata(b / "i90/hi.fits", header=True)
    assert hi.shape == (16, 12)
    assert_allclose([header["PIXPC"], header["DXMINPC"], header["DXMAXPC"]], 0.96)
    assert header["PSFPC"] == 0


def test_native_edges():
    """Rounded cell positions must not lose flux from the outermost pixels."""
    coord = np.array([-0.0456, 0.0456], dtype="f4")
    data = dict(gas_x=coord, gas_z=coord, size=np.full(2, 0.96, dtype="f4"))
    edges = image.grid(data, True, False, 0.00096, 0)
    result = image.render(data, [1, 3], True, edges, 0)
    assert result.shape == (96, 96)
    assert_allclose(result.sum(), 4, rtol=1e-12)


def test_failure_cleanup(tmp_path, monkeypatch, capsys):
    """An exception during one view must not publish the other views."""
    from postprocess import __main__ as cli

    def fail(data, bands, args, folder, grid):
        """Mimic an interrupted observation after the other worker wrote data."""
        if args.inclination == 0:
            raise ValueError("invalid 0 degree projection")
        (folder / "incomplete").touch()

    monkeypatch.setattr(cli, "observe", fail)
    target = tmp_path / "result"
    path = tmp_path / "input.npz"
    np.savez(path, gas_x=[0], gas_y=[0], gas_z=[0], size=[1], vy=[1], vz=[1], temp=[1e4], nhi=[1])
    assert main(["observe", str(path), "-i", "0", "90", "--bands", "hi",
                 "--ncores", "32", "--out", str(target)]) == 2
    assert "invalid 0 degree" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]
