"""A synthetic disc with known H I mass. All tuning parameters are illustrative."""

import numpy as np
from scipy.ndimage import map_coordinates

from .lines import MH, MSUN, PC

DX = 0.30  # kpc
HI_MASS = 5e9  # Msun, excludes helium


def galaxy(seed=42):
    """Make a reproducible gas grid and two stellar populations in physical units."""
    rng = np.random.default_rng(seed)
    shape = (112, 112, 14)
    axes = [(np.arange(n) - (n - 1) / 2) * DX for n in shape]  # cell centres, kpc
    x, y, z = np.meshgrid(*axes, indexing="ij")
    r = np.hypot(x, y)  # cylindrical radius, kpc
    phase = np.arctan2(y, x) + np.log(r / 6) / np.tan(np.deg2rad(13))
    # Logarithmic spiral with constant pitch, following Reid et al. arXiv:1910.03357.
    arms = np.exp(2 * (np.cos(4 * phase) - 1))  # four ridges with unit peak, our choice
    noise = rng.lognormal(0, 0.55, shape)  # common gas fluctuations in this test
    disc = np.exp(-4 / r - r / 7) / np.cosh(z / 0.36) ** 2
    # Central hole and vertical profile of McMillan arXiv:1608.00971, Eq. 4, rescaled.
    disc *= (0.6 + arms) * noise * (r < 16)  # truncate at 16 kpc
    volume = (DX * 1e3 * PC) ** 3  # cell volume, cm³
    nhi = disc / disc.sum() * HI_MASS * MSUN / (MH * volume)  # enforce total H I mass
    nhii = 0.32 * np.exp(-r / 5 - abs(z) / 0.38) * (0.2 + 3 * arms) * noise
    # Prescribed H II regions, not an ionisation equilibrium calculation.
    temp = 6500 + 3500 * nhii / (nhi + nhii)  # warm mixture in K, demo prescription
    vy = 220 * (1 - np.exp(-r / 2.5)) * x / r + rng.normal(0, 7, shape)
    # Adopt an asymptotically flat rotation curve, project onto +y and add bulk scatter.
    column = (nhi + nhii) * DX * 1e3 * PC  # H nuclei per cm² in one cell
    av = (column.cumsum(axis=1) - 0.5 * column) / 2.21e21
    # Foreground to cell centre, observer at -y, Güver & Özel arXiv:0903.2057.
    gas = dict(gas_x=x, gas_y=y, gas_z=z, size=np.full(shape, DX * 1e3),
               vy=vy, temp=temp, nhi=nhi, nhii=nhii, ne=nhii, gas_av=av)
    # The synthetic gas contains only atomic and ionised hydrogen. Thus ne = nHII.
    stars = _stars(rng, nhii, av)
    return {k: v.ravel().astype("f4") for k, v in {**gas, **stars}.items()}


def _stars(rng, nhii, av):
    """Sample old disc stars and young associations with known initial masses."""
    old, young = 18000, 3000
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
    young_pos = (ijk - origin + rng.uniform(-0.5, 0.5, ijk.shape)) * DX  # kpc
    xyz = np.hstack([pos, young_pos])
    # Extrapolate the column only in y and keep the transverse boundary transparent.
    coords = xyz / DX + origin  # floating-point grid indices
    coords[1] = coords[1].clip(0, nhii.shape[1] - 1)
    ext = map_coordinates(av, coords, order=1, mode="constant", cval=0)
    ext[xyz[1] < -nhii.shape[1] * DX / 2] = 0  # sources in front of the whole disc
    age = np.r_[rng.uniform(100, 12000, old), rng.uniform(1, 100, young)]  # Myr
    mass = np.r_[np.full(old, 4.98e10 / old), np.full(young, 2e8 / young)]  # Msun per SSP
    metal = 0.004 + 0.024 * np.exp(-np.hypot(*xyz[:2]) / 10)  # imposed Z gradient
    return dict(star_x=xyz[0], star_y=xyz[1], star_z=xyz[2], age=age,
                birth_mass=mass, star_Z=metal, star_av=ext)
