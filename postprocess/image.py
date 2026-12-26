"""Project along y onto a common x–z plane. Each pixel stores flux."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix


def _sigma(fwhm):
    """Convert a circular Gaussian beam FWHM in kpc to its dispersion."""
    if not np.isfinite(fwhm) or fwhm < 0:
        raise ValueError("Beam FWHM must be finite and non-negative.")
    return fwhm / np.sqrt(8 * np.log(2))  # Ma et al. arXiv:2601.22656, §3.4


def grid(data, gas, stars, pixel, fwhm):
    """Return x and z edges in kpc, including the full beam around each source."""
    if not (gas or stars):
        raise ValueError("Select gas, stars or both for the image.")
    low = np.full(2, np.inf)
    high = -low
    for key, needed in (("gas", gas), ("star", stars)):
        if not needed:
            continue
        pos = np.asarray([data[key + "_x"], data[key + "_z"]], dtype=float)
        half = np.asarray(data["size"], dtype=float) / 2000 if key == "gas" else 0
        # Half a cell side in kpc, or zero for a point source.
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
    count += 2 * int(np.ceil(pad / pixel))  # whole beam on either side
    edges = [c + (np.arange(n + 1) - n / 2) * pixel for c, n in zip(center, count)]
    # Equally spaced edges centred on the source extent.
    return tuple(edges)


def _overlap(position, side, edges):
    """Return the fraction of each cell along one axis in each intersected bin."""
    left = np.asarray(position, dtype=float) - side / 2  # left cell face
    right = left + side  # right cell face
    n = len(edges) - 1
    first = np.searchsorted(edges, left, side="right") - 1  # first touched bin
    stop = np.searchsorted(edges, right)  # exclusive upper bin
    first = np.clip(first, 0, n)
    count = np.clip(stop, 0, n) - first  # bins per cell

    # Keep only intersecting cell–pixel pairs, including coarse AMR cells.
    offsets = np.r_[0, np.cumsum(count)]  # start of each sparse row
    cell = np.repeat(np.arange(len(side)), count)
    col = first[cell] + np.arange(cell.size) - offsets[cell]  # consecutive bins
    lo = np.maximum(edges[col], left[cell])  # intersection of two intervals
    hi = np.minimum(edges[col + 1], right[cell])
    fraction = (hi - lo) / side[cell]  # overlap length divided by cell width
    return csr_matrix((fraction, col, offsets), shape=(len(side), n))


def render(data, weights, gas, edges, fwhm):
    """Project uniform cubes or point stars and return a beam-smoothed [z, x] map."""
    x, z = edges
    weights = np.asarray(weights, dtype=float)
    if gas:
        side = np.asarray(data["size"], dtype=float) / 1000  # pc to kpc
        fx = _overlap(data["gas_x"], side, x)
        fz = _overlap(data["gas_z"], side, z)
        image = (fz.T @ fx.multiply(weights[:, None])).toarray()
        # Each cell contributes its flux times the product of its x and z overlaps.
    else:
        image, _, _ = np.histogram2d(
            data["star_z"], data["star_x"], (z, x), weights=weights
        )

    if fwhm:
        sigma = _sigma(fwhm) / (x[1] - x[0])  # beam dispersion in square pixels
        image = gaussian_filter(image, sigma, mode="constant", truncate=5.0)
        # A unit-sum kernel on the padded grid conserves the integrated flux.
    return image
