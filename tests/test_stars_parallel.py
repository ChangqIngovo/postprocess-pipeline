"""Verify particle order and summed spectra across worker counts."""

import numpy as np
import pytest
from speclite.filters import load_filter

from postprocess.stars import FILTERS, continuum


@pytest.mark.parametrize("dust", [False, True])
def test_parallel_continuum(dust):
    """Exercise multiple unequal chunks, including a partial final chunk."""
    rng = np.random.default_rng(52)
    wave = np.linspace(3400, 25000, 5401)
    grid = dict(wave=wave, age=np.array([0, 100]), Z=np.array([0.001, 0.02]),
                sed=rng.uniform(0.1, 2, (2, 2, wave.size)))
    n = 2437
    data = dict(birth_mass=rng.uniform(100, 1000, n), age=rng.uniform(0, 100, n),
                star_Z=rng.uniform(0.001, 0.02, n), star_av=rng.uniform(0, 4, n))
    bands = ["g", "Ks"]
    serial = continuum(data, bands, grid, 10, dust)
    parallel = continuum(data, bands, grid, 10, dust, ncores=32)
    for band in bands:
        for a, b in zip(serial[band], parallel[band]):
            np.testing.assert_array_equal(a, b)
        weights, wavelength, flux, _ = parallel[band]
        filt = load_filter(FILTERS[band])
        jy = 3631 * filt.get_ab_maggies(flux, wavelength)  # Hogg et al. arXiv:astro-ph/0210394
        np.testing.assert_allclose(weights.sum(), jy, rtol=1e-12)
