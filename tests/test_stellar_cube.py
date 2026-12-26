"""Check per-pixel continuum spectra against independent broadband photometry."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from speclite.filters import load_filter

from postprocess import image, stars


@pytest.fixture
def scene():
    """Use variable SSPs, repeated sky positions and particles on pixel edges."""
    rng = np.random.default_rng(17)
    wave = np.linspace(3400, 25000, 541)
    grid = dict(wave=wave, age=np.array([0., 1., 200.]), Z=np.array([0.001, 0.02]),
                sed=rng.uniform(0.1, 2, (2, 3, wave.size)))
    n = 2049  # one more star than a full batch at 64 wavelengths
    data = dict(age=rng.uniform(0, 200, n), birth_mass=rng.uniform(1, 1000, n),
                star_Z=rng.uniform(0.001, 0.02, n), star_av=rng.uniform(0, 4, n),
                star_x=np.zeros(n), star_z=np.zeros(n))
    data["star_x"][:3], data["star_z"][:3] = [-1, 2, 1], [-1, 1, -1]
    edges = np.arange(-1, 3), np.arange(-1, 2)
    return data, grid, edges


@pytest.mark.parametrize("band", stars.FILTERS)
@pytest.mark.parametrize("dust", [False, True])
def test_blocks(scene, band, dust):
    """Aperture sums recover the spectrum and filter integration recovers each pixel."""
    data, grid, edges = scene
    weights, wave, spec, _ = stars.continuum(data, [band], grid, 10, dust)[band]
    images = image.render(data, weights, False, edges, 0)
    assert np.ptp(np.diff(wave)) > 0  # the native grid includes irregular filter knots
    cube = np.empty((len(wave), *images.shape))
    for ncores in (1, 32):
        offset = 0
        for start, block in stars.blocks(data, band, grid, 10, dust, edges, ncores):
            assert block.dtype == np.float64 and block.flags.c_contiguous
            assert block.shape[1:] == images.shape and start == offset
            offset += len(block)
            if ncores == 1:
                cube[start:offset] = block
            else:
                assert_array_equal(cube[start:offset], block)
        assert offset == len(wave)

    assert_allclose(cube.sum(axis=(1, 2)), spec, rtol=1e-12)
    filt = load_filter(stars.FILTERS[band])
    jy = 3631 * filt.get_ab_maggies(cube, wave, axis=0)  # Hogg et al. arXiv:astro-ph/0210394
    assert_allclose(jy, images, rtol=1e-12)
    assert_array_equal(cube[:, 1, 0], 0)  # empty pixel


def test_outside(scene):
    """Reject a cropped aperture that would silently discard stellar light."""
    data, grid, edges = scene
    data["star_x"][0] -= 1
    with pytest.raises(ValueError, match="star_x"):
        next(stars.blocks(data, "g", grid, 10, False, edges))
