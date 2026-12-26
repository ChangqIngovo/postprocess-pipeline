"""Spectral line cubes conserve sky flux and keep gas velocities local."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from postprocess import image, lines, ppv, view


def _cube(data, flux, sky, velo, sigma=0, angle=90, ncores=1):
    """Verify the streaming contract while collecting a small reference cube."""
    result = []
    first = 0
    for start, block in ppv.blocks(data, flux, sky, velo, sigma, angle, ncores):
        assert start == first
        assert block.dtype == np.float64
        result.append(block)
        first += len(block)
    assert first == len(velo) - 1
    return np.concatenate(result)


@pytest.mark.parametrize("angle", [0, 35, 90])
def test_velocity(angle):
    """Opposite motions separate on the sky and reverse sign between axial views."""
    data = dict(gas_x=[-0.5, 0.5], gas_y=[0, 0], gas_z=[0, 0], size=[500, 500],
                vy=[20, -20], vz=[-30, 30], temp=[100, 100])
    gas = view.project(data, angle, True, False)
    sky = (np.array([-1., 0., 1.]), np.array([-1., 1.]))
    velo = np.arange(-80.5, 81)
    cube = _cube(gas, [2, 7], sky, velo, sigma=4, angle=angle)
    assert_allclose(cube.sum(axis=0), [[2, 7]], atol=1e-14)
    centres = (velo[:-1] + velo[1:]) / 2  # velocity in each channel
    mean = centres @ cube[:, 0, :] / cube[:, 0, :].sum(axis=0)  # velocity centroid
    assert_allclose(mean, gas["vy"], atol=1e-12)


def test_refined():
    """Eight co-moving child cells give the same spectrum at each sky position."""
    child = np.array(np.meshgrid([-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]))
    data = {"gas_" + axis: np.r_[0, coord.ravel()] for axis, coord in zip("xyz", child)}
    data.update(size=[2000] + [1000] * 8, temp=np.full(9, 5000), vy=np.full(9, 7), vz=np.full(9, -5))
    gas = view.project(data, 45, True, False)
    sky = image.grid(gas, True, False, 0.17, 0, 45)
    velo = [-200, -8, 2, 9, 50, 200]
    parent = _cube(gas, [8] + [0] * 8, sky, velo, angle=45)
    children = _cube(gas, [0] + [1] * 8, sky, velo, angle=45)
    assert_allclose(parent, children, atol=1e-16)
    assert_allclose(_cube(gas, [0] * 9, sky, velo, angle=45), 0)


def test_marginals():
    """Include unequal channel widths, mixed cell sizes and several spectral blocks."""
    rng = np.random.default_rng(9)
    n = 35_001
    data = dict(gas_x=rng.normal(size=n), gas_z=rng.normal(size=n), size=rng.uniform(20, 170, n),
                vy=rng.uniform(-80, 80, n), temp=rng.uniform(500, 15000, n))
    weights = rng.random(n)
    sky = image.grid(data, True, False, 0.145, 0, 36)
    velo = np.r_[-300, np.linspace(-150, 140, 128), 300]  # 129 channels, including a final singleton
    cube = _cube(data, weights, sky, velo, 3, 36, 32)
    serial = _cube(data, weights, sky, velo, 3, 36, 1)
    assert_array_equal(cube, serial)
    expected = lines.profile(data, weights, velo, 3)
    assert_allclose(cube.sum(axis=(1, 2)), expected, rtol=1e-12)
    integrated = np.tensordot(np.diff(velo), cube, axes=1)  # integrate per km/s over channel widths
    assert_allclose(integrated, image.render(data, weights, True, sky, 0, 36), rtol=1e-12)


def test_coarse():
    """A large projected footprint can be streamed without a dense worker cube."""
    data = dict(gas_x=[0, 0], gas_z=[0, 0], size=[2000, 1000], vy=[-9, 15], temp=[100, 200])
    sky = image.grid(data, True, False, 0.01, 0)
    velo = [-50, 0, 50]
    cube = _cube(data, [3, 1], sky, velo, ncores=2)
    assert_allclose(cube.sum(axis=0) * 50, image.render(data, [3, 1], True, sky, 0), atol=1e-16)
