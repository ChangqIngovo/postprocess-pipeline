"""Local, optically thin hydrogen lines from cubic gas cells."""

import numpy as np

from .parallel import map_batches

PC = 3.085677581491367e18  # cm
MSUN = 1.98841e33  # g
MH = 1.673773e-24  # g per H atom, QUOKKA thermophotochemistry_handwritten/network.hpp
HI_MASS = 2.356e5  # Msun per (Jy km/s Mpc²), Jones et al. arXiv:1802.00053, Eq. 1
KB = 1.380649e-16  # erg/K
PLANCK = 6.62607015e-27  # erg s
# SDSS vacuum reference for the unresolved H-alpha line (not the air wavelength).
# https://www.sdss4.org/dr16/spectro/spectro_basics/
HA_REST_AA = 6564.614
HA_REST_HZ = 299_792_458.0 / (HA_REST_AA * 1e-10)  # exact c in m/s
XRAY_MIN = 1e5  # K, minimum temperature of an emitting hot cell
HA_MIN, HA_MAX = 500.0, 30_000.0  # K, our warm-gas selection


def _temperature(data):
    """Read kinetic temperatures in K without clipping invalid cells."""
    temp = np.asarray(data["temp"], dtype=float)
    if not np.isfinite(temp).all() or np.any(temp <= 0):
        raise ValueError("Gas temperatures must be finite and positive.")
    return temp


def ha_coefficient(temp):
    """Return the case B Hα energy coefficient in erg cm³/s for warm hydrogen."""
    t4 = temp / 1e4  # temperature in units of 10⁴ K
    alpha = 1.17e-13 * t4 ** (-0.942 - 0.031 * np.log(t4))
    # Huang et al. arXiv:2511.05056, Eq. 1, in cm³/s.
    return alpha * PLANCK * HA_REST_HZ  # photon energy times recombination coefficient


def flux(data, band, distance):
    """Return each cell's integrated flux at distance in Mpc.

    H I is in Jy km/s. Hα is in erg/s/cm² and includes only case B
    recombination at 500–30,000 K. Other cells contribute zero Hα.
    Number densities are in cm⁻³ and cell side lengths in pc.
    """
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Distance must be finite and positive.")
    volume = (np.asarray(data["size"], dtype=float) * PC) ** 3  # cm³ per cube
    if band == "hi":
        mass = data["nhi"] * volume * MH / MSUN  # H I only, in solar masses
        return mass / (HI_MASS * distance**2)
    if band != "ha":
        raise ValueError("The line band must be 'hi' or 'ha'.")

    temp = _temperature(data)
    warm = (temp >= HA_MIN) & (temp <= HA_MAX)  # model cut to avoid extrapolation
    energy = np.zeros_like(temp)
    energy[warm] = ha_coefficient(temp[warm])
    luminosity = energy * data["ne"] * data["nhii"] * volume
    # Volume-integrated erg/s, Huang et al. arXiv:2511.05056, Eq. 5.
    area = 4 * np.pi * (distance * 1e6 * PC) ** 2  # cm² at the observer
    return luminosity / area  # Bromm & Yoshida arXiv:1102.4638, Eq. 5 integrated over ν


def velocity_edges(velocity, width, dv):
    """Cover all line centres and eight Gaussian widths on either side."""
    limit = np.max(abs(velocity) + 8 * width)
    if limit / dv > 50_000:
        raise ValueError("spectrum exceeds 100000 channels. Increase --dv or check velocity units")
    n = int(np.ceil(limit / dv))
    return np.arange(-n, n + 1) * dv


def kinematics(data, weights, edges, sigma_inst):
    """Validate the line and return shared inputs for spectra and PPV cubes."""
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all():
        raise ValueError("Supply at least two finite velocity edges.")
    width = np.diff(edges)  # km/s, including unequal channels
    if np.any(width <= 0) or not np.isfinite(sigma_inst) or sigma_inst < 0:
        raise ValueError("Use increasing edges and finite, non-negative sigma.")

    temp = _temperature(data)
    velocity = np.asarray(data["vy"], dtype=float)
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or not (velocity.shape == weights.shape == temp.shape):
        raise ValueError("Supply one velocity, temperature and weight per cell.")
    if not np.isfinite(velocity).all() or not np.isfinite(weights).all():
        raise ValueError("Velocities and weights must be finite.")

    thermal = np.sqrt(KB * temp / MH) / 1e5  # km/s, Ma et al. arXiv:2601.22656, §3.3
    sigma = np.hypot(thermal, sigma_inst)  # Ma et al. arXiv:2601.22656, §3.4
    return weights, velocity, sigma, edges


def channels(weights, velocity, sigma, edges):
    """Integrate each cell's flux over the edges of a velocity block."""
    from scipy.special import ndtr

    z = edges - velocity[:, None]  # velocity relative to the emitting gas, km/s
    z /= sigma[:, None]  # offset in Gaussian σ
    ndtr(z, out=z)  # normal CDF at each channel edge
    fraction = np.diff(z, axis=1)  # Cappellari arXiv:1607.08538, Eq. 28
    fraction *= weights[:, None]  # integrated flux in each channel
    return fraction


def profile(data, weights, edges, sigma_inst=0.0, ncores=1):
    """Average the summed profile in each velocity channel, per km/s.

    Velocities, channel edges and instrumental Gaussian sigma are in km/s.
    Flux outside the chosen window is lost. We omit Hα fine structure.
    """
    weights, velocity, sigma, edges = kinematics(data, weights, edges, sigma_inst)
    step = max(1, 250_000 // edges.size)  # two ~2 MB cell-by-channel arrays per worker

    def integrate(start):
        """Integrate one batch without writing to the shared spectrum."""
        cells = slice(start, start + step)
        fraction = channels(weights[cells], velocity[cells], sigma[cells], edges)
        return fraction.sum(axis=0)  # sum over cells

    width = np.diff(edges)  # km/s, including unequal channels
    total = np.zeros_like(width)
    for part in map_batches(integrate, range(0, weights.size, step), ncores):
        total += part  # fixed summation order for all core counts
    return total / width  # mean flux density per km/s


def freefree(temp, ne, nhii):
    """Intrinsic 0.5–2 keV hydrogen free–free emissivity in erg/s/cm³ with g_ff = 1."""
    kt = KB * temp / 1.602176634e-9  # thermal energy in keV, exact SI conversion
    fraction = np.exp(-0.5 / kt) - np.exp(-2 / kt)  # integrate exp(−E/kT) over the band
    emissivity = 1.426e-27 * np.sqrt(temp) * ne * nhii * fraction
    # Katz & Waxman arXiv:0706.3485, Eq. A1 integrated over frequency for Z = 1.
    return emissivity


def xray(data, distance):
    """Use the supplied band emissivity or compute the intrinsic hot-gas continuum."""
    emission = data.get("xray_emissivity")
    if emission is None:
        temp = _temperature(data)
        hot = temp >= XRAY_MIN  # K, colder cells are exponentially suppressed in this band
        emission = np.zeros_like(temp)
        emission[hot] = freefree(temp[hot], data["ne"][hot], data["nhii"][hot])
    volume = (np.asarray(data["size"], dtype=float) * PC) ** 3  # cell volume in cm³
    area = 4 * np.pi * (distance * 1e6 * PC) ** 2  # spherical dilution in cm²
    return emission * volume / area  # Bromm & Yoshida arXiv:1102.4638, Eq. 5 integrated over ν
