"""Velocity-resolved H I emission and self-absorption along ordered rays."""

from shutil import disk_usage
from tempfile import TemporaryFile

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.special import ndtr

from . import cube, image, lines, output
from .parallel import map_batches

COLUMN = 1.823e18  # N_HI / (Ts integral tau dv), cm^-2 / (K km/s), Chengalur et al. 2013


def _pairs(first, stop):
    """Expand a list of half-open index ranges into sparse row and column indices."""
    count = stop - first
    row = np.repeat(np.arange(len(count)), count)
    col = np.arange(row.size) + (first - np.cumsum(count) + count)[row]
    return row, col


def _strips(position, side, tol):
    """Split an axis at cell faces, merging boundaries within input precision."""
    faces, index = np.unique(np.r_[position - side / 2, position + side / 2], return_inverse=True)
    keep = np.r_[True, np.diff(faces) > tol]
    left, right = np.split((np.cumsum(keep) - 1)[index], 2)
    faces = faces[keep]
    cell, strip = _pairs(left, right)
    fraction = np.diff(faces)[strip] / (faces[right] - faces[left])[cell]
    return faces, csr_matrix((fraction, (cell, strip)), shape=(len(side), len(faces) - 1))


def _height(position, side, pixels, widths, rays, tol):
    """Use exact strips on axis and volume-averaged chord lengths at other angles."""
    if widths[1] == 0:
        return _strips(position, side, tol)
    step = side.min() / rays
    count = int(np.ceil((pixels[1] - pixels[0]) / step))
    edges = np.linspace(pixels[0], pixels[-1], (len(pixels) - 1) * count + 1)

    # Resolve the short chords at each exposed limb. Even a small covering
    # fraction can saturate, so do not mix a cloud edge with empty sky.
    radius = sum(widths) * side / 2
    order = np.argsort(position - radius)
    low = (position - radius)[order]
    high = np.maximum.accumulate((position + radius)[order])
    gap = low[1:] > high[:-1]
    left, right = low[np.r_[True, gap]], high[np.r_[gap, True]]
    offset = step * np.linspace(0, 1, 6)**3
    edges = np.sort(np.r_[edges, (left[:, None] + offset).ravel(), (right[:, None] - offset).ravel()])
    edges = edges[np.r_[True, np.diff(edges) > min(tol, 1e-4 * step)]]
    return edges, image._overlap(position, side, edges, widths)


def _response(edges, v, width, sigma):
    """Integrate the emergent brightness against each channel's instrumental response."""
    dv = edges[1] - edges[0]
    low, high = (v - 8 * width).min(), (v + 8 * width).max()
    if sigma >= dv:
        # A broad LSF is smooth across channels. Resolve the narrower Gaussian.
        step = 1.5 * min(sigma, width.min())
        knots = np.arange(np.floor(low / step), np.ceil(high / step) + 1) * step
    else:
        n = int(np.ceil(dv / (1.5 * width.min())))
        lo = max(0, np.searchsorted(edges, low) - 1)
        hi = np.searchsorted(edges, high)
        knots = np.linspace(edges[lo], edges[hi], (hi - lo) * n + 1)
        if 0 < sigma < dv / n:
            # Resolve sharp edges of the Gaussian-convolved top hat.
            extra = edges[lo:hi + 1, None] + sigma * np.array([-8, -4, 4, 8])
            knots = np.unique(np.r_[knots, extra[(extra > knots[0]) & (extra < knots[-1])]])

    # Eight-point Gauss-Lobatto includes the line centre at systemic velocity.
    p = np.polynomial.legendre.Legendre.basis(7)
    x = np.r_[-1., p.deriv().roots().real, 1.]
    delta = np.diff(knots)[:, None]
    velocity = (knots[:-1, None] + delta * (x + 1) / 2).ravel()
    weight = (delta / (56 * p(x)**2 * dv)).ravel()
    if sigma:
        first = np.maximum(0, np.searchsorted(edges, velocity - 8 * sigma) - 1)
        stop = np.minimum(len(edges) - 1, np.searchsorted(edges, velocity + 8 * sigma))
        node, channel = _pairs(first, stop)
        z = (edges[channel] - velocity[node]) / sigma
        weight = weight[node] * (ndtr(z + dv / sigma) - ndtr(z))
    else:
        node = np.arange(len(velocity))
        channel = np.repeat(np.arange(lo, hi), n * len(x))
    velocity, index = np.unique(velocity, return_inverse=True)
    response = csr_matrix((weight, (channel, index[node])), shape=(len(edges) - 1, len(velocity)))
    return velocity, response


def _transfer(paths, opacity, v, width, source, velocity, response):
    """Sum each cell's emission behind its own foreground optical depth."""
    paths = paths.tocsc()
    counts = np.diff(paths.indptr)
    ray = np.flatnonzero(counts)
    ray_id = np.repeat(np.arange(len(ray)), counts[ray])
    peak = opacity[paths.indices] * paths.data
    flux = np.zeros((len(ray), response.shape[0]))
    tau_max = np.zeros(len(ray))
    low, high = v - 8 * width, v + 8 * width
    step = max(1, 262_144 // paths.nnz)  # bound the segment-by-velocity arrays
    for i in range(0, len(velocity), step):
        window = slice(i, i + step)
        samples = velocity[window]
        active = (high >= samples[0]) & (low <= samples[-1])
        if not active.any():
            continue
        use = active[paths.indices]
        cell, group = paths.indices[use], ray_id[use]
        start = np.r_[0, 1 + np.flatnonzero(np.diff(group))]
        rows = group[start]
        u = (samples - v[cell, None]) / width[cell, None]
        tau = peak[use, None] * np.exp(-0.5 * u**2)
        total = np.add.reduceat(tau, start, axis=0)
        tau_max[rows] = np.maximum(tau_max[rows], total.max(axis=1))
        # Exclusive prefix sum, reset at the first (nearest) cell of each ray.
        front = np.empty_like(tau)
        front[0] = 0.
        np.cumsum(tau[:-1], axis=0, out=front[1:])
        front -= np.repeat(front[start], np.diff(np.r_[start, len(cell)]), axis=0)
        emission = source[cell, None] * (-np.expm1(-tau)) * np.exp(-front)
        brightness = np.add.reduceat(emission, start, axis=0)
        flux[rows] += (response[:, window] @ brightness.T).T
    return ray, flux, tau_max


def _project(snapshot, sky, edges, args, buffer, folder):
    """Project one x strip at a time. All lengths here are in pc."""
    active = sky["nhi"] > 0
    if not active.any():
        active[:] = True
    v, temp, size, nhi = (sky[key][active].astype(float) for key in ("vy", "temp", "size", "nhi"))
    spin = (np.full_like(temp, args.spin_temp) if args.spin_temp is not None
            else sky[args.spin_source][active].astype(float))
    width = np.hypot(np.sqrt(lines.KB * temp / lines.MH) / 1e5, args.hi_turbulence)
    opacity = nhi * lines.PC / (COLUMN * spin * np.sqrt(2 * np.pi) * width)  # line centre per pc
    channels = lines.velocity_edges(v, np.hypot(width, args.sigma), args.dv)
    velocity, response = _response(channels, v, width, args.sigma)
    # Match the mass-to-flux convention of lines.flux as tau and Tbg tend to zero.
    scale = COLUMN * lines.PC**2 * lines.MH / (lines.MSUN * lines.HI_MASS * args.distance**2)
    px, ph = (axis * 1000 for axis in edges)
    x, h = (sky[key][active].astype(float) * 1000 for key in ("gas_x", "gas_z"))
    # On a ray towards +y, +z, disjoint cubes are ordered by y+z even across AMR levels.
    order = snapshot["gas_y"][active].astype(float) + snapshot["gas_z"][active]
    widths = image._widths(args.inclination)
    # A rounding error at a pixel edge can copy the whole peak into its neighbour.
    precision = max(float(np.spacing(abs(snapshot["gas_" + a]).max())) for a in "xyz")
    tol = 4 * max(1000 * precision, float(np.spacing(sky["size"].max())))
    tol = min(tol, size.min() / 2, (px[1] - px[0]) / 2)
    faces, columns = _strips(x, size, tol)
    columns = columns.tocsc()
    dx = np.diff(faces)
    fx = image._overlap(faces[:-1] + dx / 2, dx, px)

    def column(i):
        selection = slice(columns.indptr[i], columns.indptr[i + 1])
        index = columns.indices[selection]
        sort = np.lexsort((h[index], order[index]))
        j = index[sort]
        bounds, paths = _height(h[j], size[j], ph, widths, args.hi_rays, tol)
        dh = np.diff(bounds)
        volume = size[j]**3 * columns.data[selection][sort]
        # Cell volume inside the ray divided by the ray's cross section.
        paths.data *= np.repeat(volume / dx[i], np.diff(paths.indptr)) / dh[paths.indices]
        ray, tb, peak = _transfer(paths, opacity[j], v[j], width[j], spin[j] - args.hi_background,
                                  velocity, response)
        area = dx[i] * dh[ray]
        fh = image._overlap(bounds[ray] + dh[ray] / 2, dh[ray], ph)
        flux = fh.T @ (tb * (scale * area[:, None]))
        tau = np.zeros(len(ph) - 1)
        count = np.diff(fh.indptr)
        hit = fh.data > np.repeat(np.minimum(0.5, tol / dh[ray]), count)
        np.maximum.at(tau, fh.indices[hit], np.repeat(peak, count)[hit])
        return i, flux, tau

    pixels = np.zeros((len(ph) - 1, len(px) - 1))
    tau = np.zeros_like(pixels)
    spectrum = np.zeros(len(channels) - 1)
    planes = None
    if "hi" in args.cube:
        # The temporary float64 cube and the float32 FITS coexist during writing.
        if 12 * len(spectrum) * pixels.size > disk_usage(folder).free:
            raise ValueError("insufficient space for the H I transfer cube")
        planes = np.memmap(buffer, dtype=float, mode="w+", shape=(len(spectrum), *pixels.shape))
    occupied = np.flatnonzero(np.diff(columns.indptr))
    for i, flux, peak in map_batches(column, occupied, args.workers):
        spectrum += flux.sum(axis=0)
        for k in range(fx.indptr[i], fx.indptr[i + 1]):
            ix, fraction = fx.indices[k], fx.data[k]
            pixels[:, ix] += fraction * flux.sum(axis=1) * args.dv
            if fraction * dx[i] > tol:
                tau[:, ix] = np.maximum(tau[:, ix], peak)
            if planes is not None:
                planes[:, :, ix] += fraction * flux.T
    axis = (channels[:-1] + channels[1:]) / 2
    return pixels, axis, spectrum, tau, planes


def observe(snapshot, sky, edges, fwhm, args, path):
    """Write a transfer map, spectrum, peak optical depths and optional PPV cube."""
    sigma = image._sigma(fwhm) / (edges[0][1] - edges[0][0])
    with TemporaryFile(dir=path.parent) as buffer:
        pixels, axis, flux, tau, planes = _project(snapshot, sky, edges, args, buffer, path.parent)
        if sigma:
            pixels = gaussian_filter(pixels, sigma, mode="constant", truncate=5)
        args.hi_thin_flux = float(lines.flux(sky, "hi", args.distance).sum())
        product = output.write(path, "hi", pixels, edges, axis, flux, None, args, tau)
        if planes is not None:
            step = max(1, 4_194_304 // pixels.size)
            blocks = ((i, planes[i:i + step]) for i in range(0, len(axis), step))
            product["cube"] = cube.write(path, blocks, sigma)
        return product
