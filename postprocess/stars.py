"""Stellar continuum and photon-counting photometry for a local galaxy."""

from pathlib import Path

import numpy as np
from astropy import units as u
from scipy.interpolate import RegularGridInterpolator, interp1d

from .parallel import check_cores, map_batches

FILTERS = {
    "g": "sdss2010-g",
    "r": "sdss2010-r",
    "i": "sdss2010-i",
    "J": "twomass-J",
    "H": "twomass-H",
    "Ks": "twomass-Ks",
}
LSUN = 3.826e33  # erg/s, Bruzual & Charlot, GALAXEV manual §3.3


def load(path, mass_cut=None):
    """Read population spectra or isochrones indexed by initial stellar mass."""
    if not Path(path).is_file():
        if mass_cut is not None:
            raise ValueError("resolved stars require --ssp with single-star isochrones")
        raise ValueError("missing stellar templates. Run 'python -m postprocess prepare' or set --ssp")
    axes = ("Z", "age", "wave") if mass_cut is None else ("Z", "age", "mass", "wave")
    keys = (*axes, "sed")
    src = np.load(path, allow_pickle=False)
    if not isinstance(src, np.lib.npyio.NpzFile):
        raise ValueError("Supply an SSP grid in NPZ format.")
    with src:
        if mass_cut is not None and "mass" not in src.files:
            raise ValueError("resolved stars require --ssp with initial mass and per-star spectra")
        if not set(keys).issubset(src.files):
            raise ValueError("stellar grid requires " + ", ".join(keys))
        grid = {key: src[key] for key in keys}
        library = str(src["library"].item()) if "library" in src.files else Path(path).name

    for key, a in grid.items():
        if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError(f"SSP {key} must contain finite real numbers.")
    for key in axes:
        a = grid[key].astype(float, copy=False)
        if a.ndim != 1 or a.size < 2 or np.any(np.diff(a) <= 0):
            raise ValueError(f"SSP {key} must be strictly increasing.")
        if a[0] < 0 or (key != "age" and a[0] == 0):
            raise ValueError(f"Invalid lower bound for SSP {key}.")
        grid[key] = a
    shape = tuple(grid[key].size for key in axes)
    if grid["sed"].shape != shape or np.any(grid["sed"] < 0):
        raise ValueError(f"stellar sed must be non-negative with shape {shape}")
    if mass_cut is not None:
        _split_imf(grid, mass_cut)
    grid["library"] = library
    return grid


def _split_imf(grid, cut):
    """Integrate the QUOKKA Chabrier IMF only below the single-star threshold."""
    mass, sed = grid["mass"], grid["sed"]
    if not 1 <= cut < 120 or mass[0] > 0.08 or mass[-1] < 120:
        raise ValueError("isochrones must cover 0.08-120 Msun with a split in [1, 120)")

    # Integrate dN/dln M over each linear mass interpolation interval.
    edges = np.unique(np.r_[0.08, 1.0, mass[(mass > 0.08) & (mass < cut)], cut])
    lo, hi = np.log(edges[:-1, None]), np.log(edges[1:, None])
    nodes, weights = np.polynomial.legendre.leggauss(12)
    m = np.exp((lo + hi + (hi - lo) * nodes) / 2)
    normal = np.exp(-0.5 * (np.log10(m / 0.2) / 0.55) ** 2)
    join = np.exp(-0.5 * (np.log10(1 / 0.2) / 0.55) ** 2)
    counts = weights * (hi - lo) / 2 * np.where(m < 1, normal, join * m**-1.35)
    k = np.searchsorted(mass, m)
    frac = (m - mass[k - 1]) / (mass[k] - mass[k - 1])
    w = np.zeros_like(mass)
    np.add.at(w, k - 1, counts * (1 - frac))
    np.add.at(w, k, counts * frac)

    # Row zero is per formed low-mass Msun. All other rows are per star.
    low = np.einsum("zamw,m->zaw", sed, w / (w @ mass))
    first = np.searchsorted(mass, cut, side="right") - 1
    grid["mass"] = np.r_[0.0, mass[first:]]
    grid["sed"] = np.concatenate([low[:, :, None, :], sed[:, :, first:]], axis=2)
    grid["mass_cut"] = cut


def _curve(wave):
    """Evaluate CCM89 once per passband before dispatching stellar batches."""
    from dust_extinction.parameter_averages import CCM89

    return CCM89(Rv=3.1)(np.asarray(wave) * u.AA)
    # Aλ/A_V, Cardelli et al. (1989), also Ksoll et al. arXiv:2007.08391, Eq. 3.


def _screen(curve, av):
    """Convert a normalised extinction law and A_V in mag to transmission."""
    av = np.asarray(av, dtype=float)
    if not np.isfinite(av).all() or np.any(av < 0):
        raise ValueError("A_V must be finite and non-negative.")
    return 10 ** (-0.4 * av * curve)  # Hogg arXiv:2206.00989, Eqs. 31–32


def transmission(wave, av):
    """Return the CCM89 screen transmission for broadcastable Å and A_V arrays."""
    return _screen(_curve(wave), av)


def _age(age, nodes):
    """Use log age, with a linear first interval when the SSP includes newborns."""
    if nodes[0] > 0:
        return np.log10(age)  # positive ages, Myr
    first = nodes[1]
    young = np.minimum(age / first, 1) - 1  # map [0, first] to [-1, 0]
    return young + np.log10(np.maximum(age, first) / first)  # continuous at first


def _model(grid, response):
    """Preserve both spectral features and filter knots within the passband."""
    source = grid["wave"]
    low, high = response.wavelength[[0, -1]]
    if source[0] > low or source[-1] < high:
        raise ValueError(f"SSP wavelengths do not cover {response.name}.")
    native = source[(source >= low) & (source <= high)]
    wave = np.union1d(native, response.wavelength)
    sed = interp1d(source, grid["sed"], copy=False, assume_sorted=True)(wave)
    axes = np.log10(grid["Z"]), _age(grid["age"], grid["age"])
    if "mass" in grid:
        axes += (grid["mass"],)
    # Interpolate Lλ linearly in log Z, log age and, for single stars, mass.
    return wave, RegularGridInterpolator(axes, np.ascontiguousarray(sed), bounds_error=True)


def _sources(data, grid, distance, dust):
    """Validate stellar particles and return SSP coordinates, flux scales and A_V."""
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Distance must be finite and positive.")
    keys = ["birth_mass", "star_Z", "age"] + (["star_av"] if dust else [])
    if not set(keys).issubset(data):
        raise ValueError(f"Stellar continuum requires {', '.join(keys)}.")
    stars = {key: np.asarray(data[key], dtype=float) for key in keys}
    mass = stars["birth_mass"]
    for key, a in stars.items():
        if a.ndim != 1 or not a.size or a.shape != mass.shape or not np.isfinite(a).all():
            raise ValueError(f"Supply one finite {key} per star.")
    if np.any(mass <= 0):
        raise ValueError("Stellar birth_mass must be positive.")
    for key, axis in (("age", grid["age"]), ("star_Z", grid["Z"])):
        # A float32 endpoint may round just above or below its float64 value.
        values = np.asarray(data[key])
        if np.any(values < float(axis[0])) or np.any(values > float(axis[-1])):
            raise ValueError(f"{key} outside the SSP grid [{axis[0]}, {axis[-1]}].")
        stars[key] = np.clip(stars[key], axis[0], axis[-1])  # boundary roundoff only

    points = np.column_stack((np.log10(stars["star_Z"]), _age(stars["age"], grid["age"])))
    if "is_single" in data:
        if "mass" not in grid:
            raise ValueError("resolved stars require a mass-indexed isochrone grid")
        single = np.asarray(data["is_single"], dtype=bool)
        if np.any((mass[single] < grid["mass_cut"]) | (mass[single] > 120)):
            raise ValueError("individual star outside the adopted IMF mass range")
        points = np.column_stack((points, np.where(single, mass, 0.0)))
        mass = np.where(single, 1.0, mass)
    # These coordinates match the interpolation axes in _model().
    scale = mass * LSUN / (4 * np.pi * (distance * u.Mpc.to(u.cm)) ** 2)
    # Formed-mass weighting, Bruzual & Charlot arXiv:astro-ph/0309134, Eq. 1.
    # SSP sum as in Somerville et al. arXiv:2102.00108, p. 5.
    # Local flux dilution, Hogg arXiv:2206.00989, Eq. 23.
    return points, scale, stars.get("star_av")


def _flux(model, points, scale, av, curve, batch):
    """Evaluate the received Fλ for a batch of stellar populations."""
    flux = model(points[batch])
    flux *= scale[batch, None]  # Hogg arXiv:2206.00989, Eq. 23
    if curve is not None:
        flux *= _screen(curve, av[batch, None])  # Hogg arXiv:2206.00989, Eq. 31
    return flux


def _band(grid, response, points, scale, av, ncores):
    """Share the filter and SSP grid, then sum independent batches in input order."""
    from speclite.filters import FilterConvolution

    wave, model = _model(grid, response)
    convolve = FilterConvolution(response, wave, photon_weighted=True, interpolate=True)
    curve = _curve(wave) if av is not None else None

    def spectrum(batch):
        """Return only particle Jy and one summed spectrum for this batch."""
        flux = _flux(model, points, scale, av, curve, batch)
        jy = 3631 * (convolve(flux) / response.ab_zeropoint.value)
        # Same photon-counting integral as get_ab_maggies on the fixed grid,
        # Hogg arXiv:2206.00989, Eqs. 1–3 and Hogg et al. arXiv:astro-ph/0210394, Eq. 4.
        return batch, jy, flux.sum(axis=0)  # aperture sum, Somerville et al. arXiv:2102.00108

    weights = np.empty_like(scale)
    total = np.zeros_like(wave)
    step = max(1, 500_000 // wave.size)  # about 4 MB per spectral array, independent of ncores
    jobs = (slice(i, i + step) for i in range(0, scale.size, step))
    for batch, jy, partial in map_batches(spectrum, jobs, ncores):
        weights[batch] = jy
        total += partial  # ordered floating-point sum, identical at every worker count
    return weights, wave, total, response(wave)


def continuum(data, bands, grid, distance, dust=False, ncores=1):
    """Return each band's stellar Jy, Å, summed Fλ (erg/s/cm²/Å) and response.

    Populations and individual stars use initial mass in Msun, age in Myr
    and absolute metallicity. Distance is in Mpc. Fλ is the
    spectrum reaching the observer before multiplication by the filter.
    """
    from speclite.filters import load_filter

    points, scale, av = _sources(data, grid, distance, dust)
    result = {}
    for band in bands:
        if band not in FILTERS:
            raise ValueError(f"Unknown stellar band {band}.")
        response = load_filter(FILTERS[band])
        result[band] = _band(grid, response, points, scale, av, ncores)
    return result


def _pixels(data, edges, count):
    """Bin projected stars once, including the last edge as in np.histogram2d."""
    bins = []
    for key, axis in zip(("star_x", "star_z"), edges):
        pos = np.asarray(data[key], dtype=float)
        if pos.shape != (count,) or not np.all((axis[0] <= pos) & (pos <= axis[-1])):
            raise ValueError(f"{key} must have one coordinate per star inside the map")
        bins.append(np.minimum(np.searchsorted(axis, pos, side="right") - 1, len(axis) - 2))
    return bins[1] * (len(edges[0]) - 1) + bins[0]  # flatten in [height, x] order


def blocks(data, band, grid, distance, dust, edges, ncores=1):
    """Yield native (start, Fλ[wavelength, height, x]) slabs before filtering or PSF."""
    from speclite.filters import load_filter

    check_cores(ncores)
    if band not in FILTERS:
        raise ValueError(f"Unknown stellar band {band}.")
    points, scale, av = _sources(data, grid, distance, dust)
    wave, model = _model(grid, load_filter(FILTERS[band]))
    curve = _curve(wave) if av is not None else None
    nx, ny = (len(axis) - 1 for axis in edges)
    pixels = _pixels(data, edges, scale.size)

    def render(start):
        """Interpolate a short wavelength interval, accumulating stars in input order."""
        end = min(start + width, wave.size)
        chunk = RegularGridInterpolator(model.grid, model.values[..., start:end])
        law = None if curve is None else curve[start:end]
        images = np.zeros((end - start, ny * nx))
        batch_size = 131_072 // (end - start)  # ≤1 MiB per stellar spectral array
        for i in range(0, scale.size, batch_size):
            batch = slice(i, i + batch_size)
            flux = _flux(chunk, points, scale, av, law, batch)
            np.add.at(images.T, pixels[batch], flux)  # Fλ sum, Somerville et al. arXiv:2102.00108
        return start, images.reshape(end - start, ny, nx)

    # Group adjacent wavelengths so a full-disc view does not re-bin every star
    # for only one or two channels. map_batches queues at most two slabs per worker.
    width = max(1, min(64, 2_097_152 // (ny * nx)))  # 16 MiB per slab or one large plane
    workers = min(ncores, max(1, 16_777_216 // (width * ny * nx)))  # ~256 MiB queued per view
    yield from map_batches(render, range(0, wave.size, width), workers)
