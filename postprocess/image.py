"""Render flux per pixel from centres already projected to (x, z sin i − y cos i)."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix

from .parallel import map_batches


def _sigma(fwhm):
    """Convert a circular Gaussian beam FWHM in kpc to its dispersion."""
    if not np.isfinite(fwhm) or fwhm < 0:
        raise ValueError("Beam FWHM must be finite and non-negative.")
    return fwhm / np.sqrt(8 * np.log(2))  # Ma et al. arXiv:2601.22656, §3.4


def _widths(inclination):
    """Return the larger and smaller projected widths of a unit cube in height."""
    if not 0 <= inclination <= 90:
        raise ValueError("Inclination must be between 0 and 90 degrees.")
    angle = np.deg2rad(min(inclination, 90 - inclination))  # exact zero at both poles
    return np.cos(angle), np.sin(angle)  # top-hat widths from the y and z axes


def grid(data, gas, stars, pixel, fwhm, inclination=90):
    """Return sky edges in kpc including the projected cubes and the full beam."""
    a, b = _widths(inclination)
    if not (gas or stars):
        raise ValueError("Select gas, stars or both for the image.")
    low = np.full(2, np.inf)
    high = -low
    for key, needed in (("gas", gas), ("star", stars)):
        if not needed:
            continue
        pos = np.asarray([data[key + "_x"], data[key + "_z"]], dtype=float)
        half = 0  # point sources have no intrinsic extent
        if key == "gas":
            radius = np.asarray(data["size"], dtype=float) / 2000  # half side, kpc
            half = np.array([radius, (a + b) * radius])  # vertical supports add
        low = np.minimum(low, (pos - half).min(axis=1))  # lower faces
        high = np.maximum(high, (pos + half).max(axis=1))  # upper faces

    span = high - low  # projected extent in kpc
    center = (high + low) / 2  # common pointing for all requested bands
    pad = 5 * _sigma(fwhm)  # match the kernel truncation in render()
    if pixel is None:
        pixel = (span.max() + 2 * pad) / 320  # target ~320 pixels on the long axis
        if fwhm:
            pixel = min(pixel, fwhm / 2)  # sample the beam with at least two pixels
        if not span.any():
            pixel = fwhm / 8 if fwhm else 0.1  # one isolated point, 100 pc if unresolved
    if not np.isfinite(pixel) or pixel <= 0:
        raise ValueError("Pixel size must be finite and positive.")

    if np.prod((span + 2 * pad) / pixel + 3) > 20_000_000:
        raise ValueError("Image exceeds 20 million pixels. Increase --pixel-pc.")

    count = np.floor(span / pixel).astype(int) + 1  # include both end points
    if gas and inclination in (0, 90) and np.all(np.isclose(data["size"], pixel * 1000, rtol=1e-7, atol=0)):
        # Align one pixel per cell instead of shifting an integer-width gas grid half a pixel.
        nearest = np.rint(span / pixel).astype(int)
        aligned = np.isclose(span / pixel, nearest, rtol=1e-7, atol=0)
        count = np.where(aligned, nearest, count)
        if not pad:
            # Float32 cell centres can push a boundary a few ulps beyond the last pixel.
            pixel = max(pixel, np.max(span / count))  # cover the full grid without clipping flux
    count += 2 * int(np.ceil(pad / pixel))  # whole beam on either side
    edges = [c + (np.arange(n + 1) - n / 2) * pixel for c, n in zip(center, count)]
    # Equally spaced edges centred on the source extent.
    return tuple(edges)


def _cdf(u, a, b):
    """Integrate two convolved top hats at offset u in cell units, a ≥ b > 0."""
    d = np.maximum(0, (a + b) / 2 - np.abs(u))  # distance from nearest outer edge
    ramp = np.minimum(d, b)  # width sampled on the triangular wing
    tail = (d - ramp + 0.5 * ramp * (ramp / b)) / a  # rectangle plus triangle
    return np.where(u < 0, tail, 1 - tail)  # reflection about the cell centre


def _overlap(position, side, edges, widths=(1, 0)):
    """Return the fraction of each cell along one axis in each intersected bin."""
    a, b = widths
    position = np.asarray(position, dtype=float)
    half = side * (a + b) / 2  # projected half-width
    left, right = position - half, position + half  # projected faces
    n = len(edges) - 1
    first = np.searchsorted(edges, left, side="right") - 1  # first touched bin
    stop = np.searchsorted(edges, right)  # exclusive upper bin
    first = np.clip(first, 0, n)
    count = np.clip(stop, 0, n) - first  # bins per cell

    # Keep only intersecting cell–pixel pairs, including coarse AMR cells.
    offsets = np.r_[0, np.cumsum(count)]  # start of each sparse row
    cell = np.repeat(np.arange(len(side)), count)
    col = first[cell] + np.arange(cell.size) - offsets[cell]  # consecutive bins
    if b == 0:  # along x or for an axis-aligned view
        lo = np.maximum(edges[col], left[cell])  # intersection of two intervals
        hi = np.minimum(edges[col + 1], right[cell])
        fraction = (hi - lo) / side[cell]  # overlap length divided by cell width
    else:
        lo = (edges[col] - position[cell]) / side[cell]  # lower edge in cell units
        hi = (edges[col + 1] - position[cell]) / side[cell]  # upper edge
        fraction = _cdf(hi, a, b) - _cdf(lo, a, b)  # exact bin integral
    return csr_matrix((fraction, col, offsets), shape=(len(side), n))


def render(data, weights, gas, edges, fwhm, inclination=90, ncores=1):
    """Project uniform cubes or point stars, returning a smoothed [height, x] map."""
    widths = _widths(inclination)
    x, z = edges
    weights = np.asarray(weights, dtype=float)
    if gas:
        side = np.asarray(data["size"], dtype=float) / 1000  # pc to kpc
        sx, sz = np.asarray(data["gas_x"]), np.asarray(data["gas_z"])
        image = np.zeros((z.size - 1, x.size - 1))

        def project(batch):
            """Accumulate independent cell footprints without a shared write."""
            fx = _overlap(sx[batch], side[batch], x)
            fz = _overlap(sz[batch], side[batch], z, widths)
            return fz.T @ fx.multiply(weights[batch, None])  # cell flux times both overlaps

        step = 32_768  # limit the sparse footprint arrays for large grids
        batches = (slice(i, i + step) for i in range(0, side.size, step))
        for part in map_batches(project, batches, ncores):
            rows = part.tocoo()  # sparse product has one entry per occupied pixel
            image[rows.row, rows.col] += rows.data
    else:
        image, _, _ = np.histogram2d(
            data["star_z"], data["star_x"], (z, x), weights=weights
        )

    if fwhm:
        sigma = _sigma(fwhm) / (x[1] - x[0])  # beam dispersion in square pixels
        image = gaussian_filter(image, sigma, mode="constant", truncate=5.0)
        # A unit-sum kernel on the padded grid conserves the integrated flux.
    return image
