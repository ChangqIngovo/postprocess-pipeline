"""Check the gas calculation against serial spectra and direct sightlines."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from postprocess import extinction, lines
from postprocess.view import direction


def test_profile_parallel():
    """Use more than 32 batches and a short final batch with a wide velocity window."""
    rng = np.random.default_rng(2)
    n = 34_501
    gas = {"temp": rng.uniform(500, 30_000, n), "vy": rng.uniform(-180, 180, n)}
    weights = rng.random(n)
    edges = np.linspace(-400, 400, 251)
    serial = lines.profile(gas, weights, edges, sigma_inst=5)
    threaded = lines.profile(gas, weights, edges, sigma_inst=5, ncores=32)
    assert_array_equal(threaded, serial)
    assert_allclose(threaded @ np.diff(edges), weights.sum(), rtol=1e-13)


@pytest.mark.parametrize("angle", [0, 43, 90])
def test_columns_parallel(angle):
    """Include shuffled cells, transparent columns, internal stars and missed rays."""
    rng = np.random.default_rng(53)
    shape = (64, 33, 16)
    dust = rng.random(shape)
    dust[0] = 0  # transparent for all viewing angles since the LOS has no x component
    cells = np.indices(shape).reshape(3, -1)[:, rng.permutation(dust.size)]
    gas = cells + 0.5  # 1 kpc cells with the lower corner at zero
    stars = rng.uniform(-1, np.array(shape)[:, None] + 1, gas.shape)
    data = dict(gas_x=gas[0], gas_y=gas[1], gas_z=gas[2], size=np.full(dust.size, 1000),
                av_per_pc=dust[tuple(cells)] / 1000,
                star_x=stars[0], star_y=stars[1], star_z=stars[2])
    serial = extinction.columns(data, angle, True, True)
    threaded = extinction.columns(data, angle, True, True, ncores=32)
    los = np.array([0, *direction(angle)])
    for key, pos in (("gas_av", gas), ("star_av", stars)):
        expected = extinction._trace(dust, pos, los)
        assert_array_equal(threaded[key], serial[key])
        assert_allclose(threaded[key], expected, rtol=1e-13, atol=1e-14)
        assert_array_equal(threaded[key][expected == 0], 0)


@pytest.mark.parametrize("angle, axis", [(0, "z"), (90, "y")])
def test_axial_star_boundaries(angle, axis):
    """Clip depths along the ray and exclude the upper sky boundary."""
    data = dict(gas_x=[0.5, 0.5], gas_y=[0.5, 0.5], gas_z=[0.5, 0.5],
                size=[1000, 1000], av_per_pc=[0.001, 0.004],
                star_x=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 1.0],
                star_y=[0.5] * 8, star_z=[0.5] * 8)
    data["gas_" + axis] = [0.5, 1.5]
    data["star_" + axis] = [-1, 0, 1, 1.25, 2, 3, 2, 2]
    result = extinction.columns(data, angle, False, True, ncores=32)
    assert_array_equal(result["star_av"], [0, 0, 1, 2, 5, 5, 5, 0])


@pytest.mark.parametrize("angle", [1e-8, 27.2, 45, 75, 90 - 1e-8])
def test_inclined_gas_slabs(angle):
    """Cross several x slabs and compare arbitrary depths and corners to direct rays."""
    rng = np.random.default_rng(29)
    dust = rng.random((10, 96, 192))  # QED patch y and z dimensions, short final slab
    dust[3] = 0
    los = np.array([0, *direction(angle)])
    serial = extinction._gas(dust, los, 1)
    threaded = extinction._gas(dust, los, 32)
    assert_array_equal(serial, threaded)
    assert_array_equal(threaded[3], 0)
    cells = rng.integers(np.array(dust.shape)[:, None], size=(3, 1000))
    cells[:, :2] = [[0, 9], [0, 95], [0, 191]]  # nearest and most distant corners
    reference = extinction._trace(dust, cells + 0.5, los)
    assert_allclose(threaded[tuple(cells)], reference, rtol=1e-13)
