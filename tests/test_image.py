"""Geometric projections, shared beam and flux conservation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from postprocess.image import grid, render


def test_footprint():
    """A 1 kpc cube overlaps four pixels in a 3:1 ratio along each axis."""
    gas = {"gas_x": [0.75], "gas_z": [1.25], "size": [1000]}
    edges = (np.arange(3), np.arange(3))
    image = render(gas, [16], True, edges, 0)
    assert_allclose(image, [[3, 1], [9, 3]])


def test_refine():
    """Eight uniform children yield the same projected flux as their parent."""
    child = np.array(np.meshgrid([-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]))
    gas = {
        "gas_x": np.r_[0, child[0].ravel()],
        "gas_z": np.r_[0, child[2].ravel()],
        "size": [2000] + [1000] * 8,
    }
    edges = grid(gas, True, False, 0.37, 0.7)
    parent = render(gas, [8] + [0] * 8, True, edges, 0.7)
    children = render(gas, [0] + [1] * 8, True, edges, 0.7)
    assert_allclose(parent, children, atol=1e-14)
    assert_allclose(parent.sum(), 8)


def test_shared_grid():
    """Cover both components, centring the full extent with room for the PSF."""
    data = {
        "gas_x": [-2], "gas_z": [1], "size": [2000],
        "star_x": [6, 6], "star_z": [-1, -1],
    }
    x, z = grid(data, True, True, None, 0.4)
    assert_allclose([x.mean(), z.mean()], [1.5, 0.5])
    assert_allclose(np.diff(z), x[1] - x[0])
    assert 320 <= len(x) - 1 <= 323
    assert x[0] < -3.84 and z[0] < -1.84  # at least 5σ for a 0.4 kpc FWHM
    stars = render(data, [1, 2], False, (x, z), 0.4)
    gas = render(data, [9], True, (x, z), 0.4)
    assert stars.shape == gas.shape == (len(z) - 1, len(x) - 1)
    assert_allclose([stars.sum(), gas.sum()], [3, 9])


def test_point():
    """A lone point has a finite pixel scale and a symmetric Gaussian beam."""
    star = {"star_x": [12.4], "star_z": [-0.5]}
    edges = grid(star, False, True, None, 0)
    assert_allclose(render(star, [7], False, edges, 0), [[7]])
    edges = grid(star, False, True, None, 0.8)
    image = render(star, [7], False, edges, 0.8)
    assert_allclose(image.sum(), 7)
    assert_allclose(image, image[::-1, ::-1])
    m = len(image) // 2
    assert_allclose(image[m, m + 4], image[m, m] / 2)  # half peak at FWHM/2


@pytest.mark.parametrize("pixel, fwhm", [(0, 0), (1, -1), (np.nan, 1)])
def test_invalid(pixel, fwhm):
    """Reject nonphysical camera scales."""
    with pytest.raises(ValueError):
        grid({"star_x": [1], "star_z": [1]}, False, True, pixel, fwhm)
