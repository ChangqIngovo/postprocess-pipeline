"""Calibrate the continuum against a flat Fν reference, independent of BC03."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from speclite.filters import load_filter

from postprocess.stars import FILTERS, continuum, load, transmission


@pytest.fixture
def grid(tmp_path):
    """Place a 1 Jy source at 1 Mpc in the first corner of a toy SSP grid."""
    wave = np.linspace(3400, 25000, 2161)
    flux = 1e-23 * 2.99792458e18 / wave**2  # per Å, Hogg arXiv:2206.00989, Eq. 6
    lum = flux * 4 * np.pi * (3.08567758149e24) ** 2 / 3.826e33  # Hogg arXiv:2206.00989, Eq. 23
    sed = np.array([[1, 2], [4, 9]])[:, :, None] * lum  # known corner ratios
    path = tmp_path / "ssp.npz"
    np.savez(path, wave=wave, sed=sed, age=[1, 100], Z=[1e-4, 0.01])
    return load(path)


def test_photometry(grid):
    """Check units, node values, log-coordinate midpoint and distance dilution."""
    data = {
        "age": [1, 100, 10, 100],
        "star_Z": [1e-4, 1e-4, 0.001, 0.01],
        "birth_mass": [1, 1, 2, 3],
    }
    result = continuum(data, FILTERS, grid, distance=2)
    assert list(result) == ["g", "r", "i", "J", "H", "Ks"]
    for band, (weights, wave, flux, response) in result.items():
        # At 2 Mpc, the midpoint gives twice the mean of four corners / 4.
        assert_allclose(weights, [0.25, 0.5, 2, 6.75], rtol=6e-5)
        filt = load_filter(FILTERS[band])
        assert_allclose(response, filt(wave))
        jy = 3631 * filt.get_ab_maggies(flux, wave)  # Hogg et al. arXiv:astro-ph/0210394, Eq. 4
        assert_allclose(jy, weights.sum(), rtol=1e-12)


def test_screen(grid):
    """Attenuate individual spectra before summing, including Hα as a scalar."""
    assert_allclose(transmission(6564.614, [0, 1]), [1, 0.47097834], rtol=1e-7)
    stars = {
        "age": [1, 1],
        "star_Z": [1e-4, 1e-4],
        "birth_mass": [1, 1],
        "star_av": [0, 1],
    }
    clear = continuum(stars, ["g", "Ks"], grid, 1)
    dusty = continuum(stars, ["g", "Ks"], grid, 1, dust=True)
    for band, (weights, wave, flux, _) in dusty.items():
        assert_allclose(weights[0], clear[band][0][0])
        fraction = (1 + transmission(wave, 1)) / 2  # one obscured star in an equal pair
        assert_allclose(flux / clear[band][2], fraction)
    assert 0 < dusty["g"][0][1] < dusty["Ks"][0][1] < 1


@pytest.mark.parametrize(
    "key, value", [("age", 0.5), ("star_Z", 0.03), ("birth_mass", 0), ("star_av", -1)]
)
def test_star_limits(grid, key, value):
    """Reject missing physical support and non-physical particle properties."""
    data = {"age": [1], "star_Z": [0.01], "birth_mass": [1], "star_av": [0]}
    data[key] = [value]
    with pytest.raises(ValueError):
        continuum(data, ["g"], grid, 1, dust=True)


def test_grid_limits(tmp_path, grid):
    """Reject uncovered filters, duplicate nodes and incomplete SSP caches."""
    grid["wave"] += 500  # lose the blue edge of g
    with pytest.raises(ValueError, match="cover"):
        continuum({"age": [1], "star_Z": [0.01], "birth_mass": [1]}, ["g"], grid, 1)
    path = tmp_path / "invalid.npz"
    grid["Z"] = [0.01, 0.01]
    np.savez(path, **grid)
    with pytest.raises(ValueError, match="increasing"):
        load(path)
    np.savez(path, age=grid["age"])
    with pytest.raises(ValueError, match="requires"):
        load(path)


def test_newborn(grid):
    """Retain zero-age populations and float32 metallicity endpoints."""
    grid["age"] = np.array([0.0, 1.0])
    data = dict(age=[0, 0.5, 1], star_Z=np.full(3, 1e-4, dtype="f4"), birth_mass=[1, 1, 1])
    weights = continuum(data, ["g"], grid, 1)["g"][0]
    assert_allclose(weights, [1, 1.5, 2], rtol=6e-5)  # linear in the first age interval


@pytest.mark.parametrize("cut", [1.0, 8.0, 9.0, 12.0])
def test_split_imf(tmp_path, grid, cut):
    """For L = 1 + M the low-mass light per Msun is 1 + N / M."""
    from scipy.integrate import quad

    def imf(m):
        lognormal = np.exp(-0.5 * (np.log10(min(m, 1) / 0.2) / 0.55) ** 2)
        return lognormal / m if m < 1 else lognormal * m**-2.35

    number = quad(imf, 0.08, cut, points=[1])[0]
    formed = quad(lambda m: m * imf(m), 0.08, cut, points=[1])[0]
    mass = np.array([0.08, 0.3, 1.0, 9.0, 20.0, 120.0])
    sed = grid["sed"][:, :, None, :] * (1 + mass[:, None])
    path = tmp_path / "iso.npz"
    np.savez(path, Z=grid["Z"], age=grid["age"], wave=grid["wave"], mass=mass, sed=sed)
    model = load(path, cut)
    assert_allclose(model["sed"][:, :, 0], grid["sed"] * (1 + number / formed), rtol=1e-10)
    data = {"age": [1, 1], "star_Z": [1e-4, 1e-4], "birth_mass": [50.0, 15.0], "is_single": [False, True]}
    for weights, *_ in continuum(data, ["g", "Ks"], model, 1).values():
        assert_allclose(weights, [50 * (1 + number / formed), 16], rtol=6e-5)


def test_resolved_needs_isochrones(tmp_path, grid):
    """A full-IMF SSP cannot supply a single star's spectrum."""
    with pytest.raises(ValueError, match="per-star"):
        load(tmp_path / "ssp.npz", 9.0)
