"""Single-cell references and velocity-channel checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from postprocess.lines import flux, profile


def test_hi():
    """One H I atom per cm³ in a pc³, then eight times the volume."""
    gas = {"size": [1, 2], "nhi": [1, 1]}
    expected = [1.049704e-7, 8.397634e-7]  # Jones et al. arXiv:1802.00053, Eq. 1
    assert_allclose(flux(gas, "hi", 1), expected, rtol=1e-6)
    assert_allclose(flux(gas, "hi", 2) * 4, expected, rtol=1e-6)


def test_ha():
    """Check case B normalization and density dependence at 10,000 K."""
    gas = {"size": [1, 1], "ne": [1, 3], "nhii": [1, 2], "temp": [1e4, 1e4]}
    expected = [8.693488435e-20, 5.216093061e-19]  # SDSS vacuum wavelength 6564.614 Angstrom
    assert_allclose(flux(gas, "ha", 1), expected, rtol=1e-6)
    assert_allclose(flux(gas, "ha", 2) * 4, expected, rtol=1e-6)


def test_ha_selection():
    """Keep the bounds and exclude cold and hot gas without clipping T."""
    gas = {
        "size": np.ones(4),
        "ne": np.ones(4),
        "nhii": np.ones(4),
        "temp": [499, 500, 30_000, 30_001],
    }
    line = flux(gas, "ha", 1)
    assert line[0] == line[3] == 0
    expected = [1.106472623e-18, 2.975065620e-20]  # same photon energy, both T limits
    assert_allclose(line[1:3], expected, rtol=1e-6)


def test_integral():
    """Conserve area in uneven bins even for a spectrally unresolved line."""
    gas = {"temp": [10, 1e4], "vy": [-15, 35]}
    edges = [-200, -50, -10, 0, 1, 20, 200]
    spectrum = profile(gas, [2, 7], edges)
    assert_allclose(spectrum @ np.diff(edges), 9)
    assert_allclose(spectrum[1] * 40, 2, rtol=1e-5)


def test_width():
    """One Gaussian sigma encloses 68.27% of the flux after convolution."""
    gas = {"temp": [1e4], "vy": [20]}
    sigma = np.hypot(9.082248, 8)  # km/s, Ma et al. arXiv:2601.22656, §§3.3–3.4
    edges = [20 - sigma, 20, 20 + sigma]
    half = profile(gas, [1], edges, sigma_inst=8) * sigma
    assert_allclose(half, [0.34134475, 0.34134475])


@pytest.mark.parametrize("temp", [0, -1, np.nan, np.inf])
def test_temperature(temp):
    """A missing or nonphysical temperature must fail before broadening."""
    with pytest.raises(ValueError, match="temperature"):
        profile({"temp": [temp], "vy": [0]}, [1], [-1, 1])


@pytest.mark.parametrize(
    "edges, sigma", [([1], 0), ([0, 0], 0), ([0, np.nan], 0), ([-1, 1], -1)]
)
def test_setup(edges, sigma):
    """Reject invalid channels and instrumental widths."""
    with pytest.raises(ValueError):
        profile({"temp": [1e4], "vy": [0]}, [1], edges, sigma)
