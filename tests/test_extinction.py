"""Check foreground path lengths independently of the projection and spectra."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from postprocess.extinction import columns, validate


def _mesh(shape):
    """Return 100 pc cubes with one magnitude per cell width."""
    xyz = np.indices(shape).reshape(3, -1)
    x, y, z = (xyz + 0.5) / 10  # lower corner at the origin, centres in kpc
    return dict(gas_x=x, gas_y=y, gas_z=z, size=np.full(x.size, 100.0),
                av_per_pc=np.full(x.size, 0.01))


@pytest.mark.parametrize("angle, axis", [(0, 2), (90, 1)])
def test_gas(angle, axis):
    """Axis-aligned gas columns include half of the emitting cell."""
    shape = (2, 3, 4)
    data = _mesh(shape)
    dust = np.arange(24.0).reshape(shape)
    data["av_per_pc"] = dust.ravel() / 100  # mag/pc
    order = np.random.default_rng(4).permutation(dust.size)
    rows = {k: v[order] for k, v in data.items()}
    result = columns(rows, angle, gas=True, stars=False)
    expected = np.cumsum(dust, axis=axis) - dust / 2  # observer at negative y or z
    assert set(result) == {"gas_av"}
    assert_allclose(result["gas_av"], expected.ravel()[order])


def test_outside():
    """Integrate only the foreground portion inside the mesh for each star."""
    data = _mesh((1, 2, 1))
    data["av_per_pc"] = [0.01, 0.03]
    data["star_x"] = [0.05] * 6 + [-0.2, 0.05]
    data["star_y"] = [-1, 0, 0.025, 0.15, 0.2, 1, 1, 1]
    data["star_z"] = [0.05] * 7 + [0.5]
    result = columns(data, 90, gas=False, stars=True)
    assert set(result) == {"star_av"}
    assert_allclose(result["star_av"], [0, 0, 0.25, 2.5, 4, 4, 0, 0], atol=1e-14)


def test_diagonal():
    """A corner crossing skips both adjacent cells on a 45 degree diagonal."""
    data = _mesh((1, 2, 2))
    data["av_per_pc"] = [0.01, 0.2, 0.2, 0.03]
    data.update(star_x=[0.05] * 3, star_y=[0.3, 0.3, 0.5], star_z=[0.3, 0.2, 0.1])
    result = columns(data, 45, gas=True, stars=True)
    diagonal = np.sqrt(2)  # in units of one cell width
    assert_allclose(result["gas_av"], diagonal * np.array([0.5, 10, 10, 2.5]))
    assert_allclose(result["star_av"], diagonal * np.array([4, 20, 0]))


def test_oblique():
    """Compare with analytic path lengths through a uniform rectangular slab."""
    data = _mesh((1, 5, 3))
    y = np.array([0.42, 0.6, 0.13, 0.2, 0.1])
    z = np.array([0.10, 0.37, 0.24, 0.55, 0.8])
    data.update(star_x=np.full(y.size, 0.05), star_y=y, star_z=z)
    dy, dz = 0.5, np.sqrt(3) / 2  # direction cosines for 30 degrees
    start = np.maximum(0, np.maximum((y - 0.5) / dy, (z - 0.3) / dz))  # kpc
    end = np.minimum(y / dy, z / dz)  # foreground boundary
    expected = np.maximum(0, end - start) * 10  # 10 mag/kpc
    result = columns(data, 30, gas=False, stars=True)
    assert_allclose(result["star_av"], expected, atol=1e-14)


@pytest.mark.parametrize("field, value", [
    ("size", 90), ("gas_y", 0.15), ("gas_y", 0.09), ("av_per_pc", -1), ("gas_z", np.nan)
])
def test_invalid(field, value):
    """Reject unequal sizes, duplicate or displaced cells and invalid metadata."""
    data = _mesh((1, 2, 1))
    data[field][0] = value
    with pytest.raises(ValueError):
        validate(data)
