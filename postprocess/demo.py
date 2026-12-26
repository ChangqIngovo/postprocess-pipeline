"""An external view of a Milky Way analogue. Distances in this generator are kpc."""

import numpy as np

from .lines import MH, MSUN, PC, freefree, ha_coefficient

CELL_PC = 100
HI_MASS = 5.55e9  # hydrogen only, Licquia et al. arXiv:1610.05769, Table 1
STELLAR_MASS = 5.43e10  # approximate present-day Msun, McMillan arXiv:1608.00971, Table 3
BAR_MASS = 9.23e9  # bulge and bar together, same reference
SFR = 1.65  # Msun/yr, Licquia & Newman arXiv:1407.1078, abstract
RETURN = 0.41  # Chabrier instantaneous recycling, Madau & Dickinson arXiv:1403.0007, §2
BAR = np.deg2rad(30)  # from the Sun–centre axis, Wegg et al. arXiv:1504.01401
HALF_BAR = 5.0  # kpc, same reference
MODEL = "milky-way-v1"
R_SUN = 8.15  # kpc along +x, Reid et al. arXiv:1910.03357, Table 3


def rotation(r):
    """Interpolate the Milky Way circular-speed fit in km/s, with a stationary centre."""
    radius = [0, 0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, R_SUN, 9, 10, 12, 14, 16]
    speed = [0, 50.73, 77.36, 116.96, 170.76, 203.80, 222.79, 232.46, 236.41,
             237.14, 236.23, 236, 234.63, 232.86, 229.65, 227.30, 225.70]
    return np.interp(r, radius, speed)  # Reid et al. arXiv:1910.03357, Tables 3–4


def arms(r, beta):
    """Place four idealised arms and the shorter Local arm. The Sun lies along +x."""
    pitch = np.deg2rad(10)  # mean pitch, Reid et al. arXiv:1910.03357, §3
    phase = beta - BAR + np.log(r / HALF_BAR) / np.tan(pitch)  # log spirals, Reid et al. §3
    delta = (phase + np.pi / 4) % (np.pi / 2) - np.pi / 4  # nearest of four ridges
    width = 0.336 + 0.036 * (r - R_SUN)  # kpc, Reid et al. Fig. 4
    offset = r * delta * np.sin(pitch)  # approximate perpendicular separation, kpc
    main = np.exp(-0.5 * (offset / width)**2) * np.clip((r - 3.6) / 1.4, 0, 1)
    # Gaussian arms taper inward to the bar, a geometric approximation.
    local = 8.26 * np.exp(-(beta - np.deg2rad(9)) * np.tan(np.deg2rad(11.4)))
    # Local arm radius, Reid et al. Table 2, valid over −8 to +34 degrees.
    ends = np.clip((21 - abs(np.rad2deg(beta) - 13)) / 5, 0, 1)  # 5 degree end tapers
    spur = np.exp(-0.5 * ((r - local) / 0.31)**2)  # radial width in kpc, Table 2
    return main + 0.7 * ends * spur  # illustrative relative amplitude


def galaxy(seed=42, cell_pc=CELL_PC):
    """Sample a 33.6 × 33.6 × 4.2 kpc box at 100 or 300 pc resolution."""
    if cell_pc not in (100, 300):
        raise ValueError("Use 100 or 300 pc cells for the whole disc.")
    rng = np.random.default_rng(seed)
    dx = cell_pc / 1000  # kpc
    shape = tuple(int(length / cell_pc) for length in (33600, 33600, 4200))
    axes = [(np.arange(n) - (n - 1) / 2) * dx for n in shape]  # cell centres, kpc
    x, y, z = np.meshgrid(*axes, indexing="ij", sparse=True)
    r = np.hypot(x, y)  # Galactocentric radius
    spiral = arms(r, np.arctan2(-y, x))  # clockwise azimuth from the solar radius
    edge = 0.5 * (1 + np.cos(np.pi * np.clip(r - 15, 0, 1)))  # taper over 15–16 kpc
    noise = rng.lognormal(0, 0.55, shape)  # imposed gas fluctuations
    height = np.tanh((z + dx/2) / 0.17) - np.tanh((z - dx/2) / 0.17)
    # Exact vertical integral of sech²(z/2h) up to a constant, h = 85 pc.
    disc = np.exp(-4 / r - r / 7) * height  # McMillan arXiv:1608.00971, Eq. 4, Table 1
    disc *= (0.6 + spiral) * noise * edge  # redistribute gas along the arms
    volume = (cell_pc * PC)**3  # cm³
    nhi = disc * (HI_MASS * MSUN / (MH * volume * disc.sum()))  # H atoms per cm³
    del disc

    temp = np.full(shape, 8000.0, dtype="f4")  # single warm H I / H II temperature, K
    nhii = np.exp(-r / 5 - abs(z) / 0.18) * (0.25 + spiral) * noise * edge
    # Illustrative H II density profile, with the same arm centrelines as H I.
    luminosity = SFR * 10**41.27  # intrinsic Hα, Kennicutt & Evans arXiv:1204.3552, Table 1
    nhii *= np.sqrt(luminosity / (ha_coefficient(8000.) * volume * np.sum(nhii**2)))
    # Case B luminosity scales with n_e n_p, here n_e = n_p = n_HII.
    del noise
    vy = -rotation(r) * x / r + rng.normal(0, 7, shape)  # circular flow and 7 km/s scatter
    vz = rng.normal(0, 7, shape)  # random vertical motions in km/s
    opacity = (nhi + nhii) * PC / 2.21e21  # mag/pc, Güver & Özel arXiv:0903.2057, Eq. 1
    gas = dict(vy=vy, vz=vz, temp=temp, nhi=nhi, nhii=nhii, ne=nhii, av_per_pc=opacity)
    data = {k: v.ravel().astype("f4") for k, v in gas.items()}
    for key, coord in zip(("gas_x", "gas_y", "gas_z"), (x, y, z)):
        data[key] = np.broadcast_to(coord.astype("f4"), shape).ravel()
    data["size"] = np.full(nhi.size, cell_pc, dtype="f4")
    hot = 0.008 * np.exp(-r / 5 - abs(z) / 0.85) * (0.6 + spiral) * edge
    # Separate illustrative hot phase, n_e = n_p in cm⁻³.
    data["xray_emissivity"] = freefree(5e6, hot, hot).ravel()  # erg/s/cm³
    data.update(_stars(rng, nhii, dx))
    data["model"] = np.array([MODEL])  # identify this mock even after renaming the NPZ
    return data


def _height(rng, scale):
    """Draw a two-sided exponential truncated at the vertical box faces."""
    u = rng.uniform(-1, 1, len(scale))
    return -np.sign(u) * scale * np.log1p(-abs(u) * (1 - np.exp(-2.1 / scale)))
    # Inverse CDF of the vertical law in McMillan arXiv:1608.00971, Eq. 3.


def _disc(rng, count, length, height):
    """Sample an exponential stellar disc of radius 16 kpc."""
    r = rng.gamma(2, length, count)  # annular weights R exp(−R/Rd), McMillan Eq. 3
    while np.any(r > 16):
        r[r > 16] = rng.gamma(2, length, np.sum(r > 16))  # condition on the model aperture
    beta = rng.uniform(-np.pi, np.pi, count)
    z = _height(rng, np.full(count, height))
    return np.array([r * np.cos(beta), -r * np.sin(beta), z])  # clockwise from +x


def _bar(rng, count):
    """Approximate the central bulge and long bar with one thickened ellipse."""
    radius = rng.beta(2, 2, count)  # surface density proportional to 1 − elliptical radius
    angle = rng.uniform(0, 2 * np.pi, count)
    u = HALF_BAR * radius * np.cos(angle)  # major axis, Wegg et al. arXiv:1504.01401
    v = 1.25 * radius * np.sin(angle)  # assumed minor axis in kpc
    x = u * np.cos(BAR) - v * np.sin(BAR)  # rotate the ellipse into the disc
    y = -u * np.sin(BAR) - v * np.cos(BAR)  # clockwise coordinate convention
    z = _height(rng, 0.18 + 0.40 * (1 - radius)**2)  # thicken the central bulge
    return np.array([x, y, z])


def _stars(rng, nhii, dx):
    """Assign birth masses to thin disc, thick disc, bar/bulge and young associations."""
    thin, thick, bar, young = np.array([11000, 4000, 3000, 3000]) * round(0.30 / dx)**2
    # Keep source counts per projected grid element fixed at the two resolutions.
    a = _disc(rng, thin, 2.50, 0.30)  # McMillan arXiv:1608.00971, §2.2 and Table 3
    b = _disc(rng, thick, 3.02, 0.90)  # thick disc, same source
    c = _bar(rng, bar)
    p = nhii.ravel()**2  # sample the local recombination emission measure
    cells = rng.choice(p.size, size=young, p=p / p.sum())
    ijk = np.array(np.unravel_index(cells, nhii.shape))
    origin = (np.array(nhii.shape)[:, None] - 1) / 2  # central index
    d = (ijk - origin + rng.uniform(-0.5, 0.5, ijk.shape)) * dx  # position within each cell
    xyz = np.hstack([a, b, c, d])
    age = np.r_[rng.uniform(100, 9000, thin), rng.uniform(9000, 12500, thick),
                rng.uniform(6000, 12000, bar), rng.uniform(0, 100, young)]  # assumed ages in Myr
    formed = SFR * 1e8  # mass formed over 100 Myr, in Msun
    old_disc = (STELLAR_MASS - BAR_MASS) / (1 - RETURN) - formed  # approximate disc birth mass
    ratio = (183 * 3.02**2) / (896 * 2.50**2)  # thick/thin, Σ₀ Rd², McMillan Table 3
    mass = np.repeat([old_disc / (1 + ratio) / thin, old_disc * ratio / (1 + ratio) / thick,
                      BAR_MASS / (1 - RETURN) / bar, formed / young], [thin, thick, bar, young])
    # Divide each component's initial mass among its BC03 stellar populations.
    metal = 0.004 + 0.024 * np.exp(-np.hypot(*xyz[:2]) / 10)  # imposed Z gradient
    metal[thin:thin+thick] *= 0.5  # lower thick-disc metallicity, illustrative
    values = dict(star_x=xyz[0], star_y=xyz[1], star_z=xyz[2], age=age, birth_mass=mass, star_Z=metal)
    return {k: v.astype("f4") for k, v in values.items()}
