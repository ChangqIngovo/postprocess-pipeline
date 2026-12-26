"""A synthetic disc with known H I mass. All tuning parameters are illustrative."""

import numpy as np

from .lines import MH, MSUN, PC, freefree

CELL_PC = 100  # default whole-disc cell width
HI_MASS = 5e9  # Msun, excludes helium


def galaxy(seed=42, cell_pc=CELL_PC):
    """Sample the same 33.6 × 33.6 × 4.2 kpc disc at 100 or 300 pc resolution."""
    if cell_pc not in (100, 300):
        raise ValueError("Use 100 or 300 pc cells for the whole disc.")
    rng = np.random.default_rng(seed)
    dx = cell_pc / 1000  # kpc
    shape = tuple(int(length / cell_pc) for length in (33600, 33600, 4200))
    axes = [(np.arange(n) - (n - 1) / 2) * dx for n in shape]  # cell centres, kpc
    x, y, z = np.meshgrid(*axes, indexing="ij", sparse=True)  # share planar fields across z
    r = np.hypot(x, y)  # cylindrical radius, kpc
    phase = np.arctan2(y, x) + np.log(r / 6) / np.tan(np.deg2rad(13))
    # Logarithmic spiral with constant pitch, following Reid et al. arXiv:1910.03357.
    arms = np.exp(2 * (np.cos(4 * phase) - 1))  # four ridges with unit peak, our choice
    noise = rng.lognormal(0, 0.55, shape)  # common gas fluctuations in this test
    disc = np.exp(-4 / r - r / 7) / np.cosh(z / 0.36) ** 2
    # Central hole and vertical profile of McMillan arXiv:1608.00971, Eq. 4, rescaled.
    disc *= (0.6 + arms) * noise * (r < 16)  # truncate at 16 kpc
    volume = (cell_pc * PC) ** 3  # cell volume, cm³
    nhi = disc / disc.sum() * HI_MASS * MSUN / (MH * volume)  # enforce total H I mass
    del disc
    nhii = 0.32 * np.exp(-r / 5 - abs(z) / 0.38) * (0.2 + 3 * arms) * noise
    # Prescribed H II regions, not an ionisation equilibrium calculation.
    del noise
    if cell_pc == 100:
        # Taper the ionised disc from 15 to 16 kpc so the box never clips a spiral arm.
        edge = np.clip(r - 15, 0, 1)  # fractional distance across the outer 1 kpc
        nhii *= 0.5 * (1 + np.cos(np.pi * edge))  # illustrative half-cosine window
    temp = np.full(shape, 6500.0)  # K, also used in empty cells with zero emissivity
    temp += np.divide(3500 * nhii, nhi + nhii, out=np.zeros_like(nhii), where=nhii > 0)
    # Interpolate between 6500 and 10000 K by ionised fraction, our demo prescription.
    vy = 220 * (1 - np.exp(-r / 2.5)) * x / r + rng.normal(0, 7, shape)
    # Adopt an asymptotically flat rotation curve, project onto +y and add bulk scatter.
    opacity = (nhi + nhii) * PC / 2.21e21  # mag/pc, Güver & Özel arXiv:0903.2057, Eq. 1
    gas = dict(vy=vy, temp=temp, nhi=nhi, nhii=nhii, ne=nhii, av_per_pc=opacity)
    # The synthetic gas contains only atomic and ionised hydrogen. Thus ne = nHII.
    stars = _stars(rng, nhii, dx)
    gas["vz"] = rng.normal(0, 7, shape)  # independent vertical bulk scatter in km/s
    data = {k: v.ravel().astype("f4") for k, v in {**gas, **stars}.items()}
    for key, coord in zip(("gas_x", "gas_y", "gas_z"), (x, y, z)):
        data[key] = np.broadcast_to(coord.astype("f4"), shape).ravel()
    data["size"] = np.full(nhi.size, cell_pc, dtype="f4")
    # Separate illustrative hot phase, leaving the warm and neutral gas unchanged.
    hot = 0.008 * np.exp(-r / 5 - abs(z) / 0.85) * (0.6 + arms) * (r < 16)
    # Adopt n_e = n_p in cm^-3, with a thicker disc and the same spiral pitch.
    data["xray_emissivity"] = freefree(5e6, hot, hot).ravel()  # erg/s/cm³, keep float64
    return data


def _stars(rng, nhii, dx):
    """Sample old disc stars and young associations with known initial masses."""
    scale = round(0.30 / dx) ** 2  # preserve the source count per projected grid element
    old, young = 18000 * scale, 3000 * scale
    radius = rng.gamma(2, 2.7, old)  # R exp(-R/Rd), McMillan arXiv:1608.00971, Eq. 3
    while np.any(radius > 16):  # sample the same outer radius as the H I disc
        radius[radius > 16] = rng.gamma(2, 2.7, np.sum(radius > 16))
    angle = rng.uniform(0, 2 * np.pi, old)  # azimuthally uniform old disc
    height = rng.laplace(0, 0.36, old)  # kpc, McMillan arXiv:1608.00971, Eq. 3
    while np.any(abs(height) > 2.1):
        height[abs(height) > 2.1] = rng.laplace(0, 0.36, np.sum(abs(height) > 2.1))
    pos = np.array([radius * np.cos(angle), radius * np.sin(angle),
                    height])  # cylindrical to Cartesian coordinates, kpc
    p = nhii.ravel() ** 2  # place young stars near peaks of the emission measure
    cells = rng.choice(p.size, size=young, p=p / p.sum())  # discrete probabilities
    ijk = np.array(np.unravel_index(cells, nhii.shape))
    origin = (np.array(nhii.shape)[:, None] - 1) / 2  # central index on each axis
    young_pos = (ijk - origin + rng.uniform(-0.5, 0.5, ijk.shape)) * dx  # kpc
    xyz = np.hstack([pos, young_pos])
    age = np.r_[rng.uniform(100, 12000, old), rng.uniform(1, 100, young)]  # Myr
    mass = np.r_[np.full(old, 4.98e10 / old), np.full(young, 2e8 / young)]  # Msun per SSP
    metal = 0.004 + 0.024 * np.exp(-np.hypot(*xyz[:2]) / 10)  # imposed Z gradient
    return dict(star_x=xyz[0], star_y=xyz[1], star_z=xyz[2], age=age,
                birth_mass=mass, star_Z=metal)
