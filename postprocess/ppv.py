"""Project channel-integrated gas emission onto the same pixels as the line maps."""

import numpy as np
from scipy.sparse import csr_matrix

from . import image, lines
from .parallel import map_batches


def _footprint(fx, fz):
    """Form each cell's separable 2D footprint using only touched pixels."""
    dx, dz = np.diff(fx.indptr), np.diff(fz.indptr)
    count = dx * dz  # all pairs of nonzero horizontal and vertical overlaps
    ptr = np.r_[0, np.cumsum(count)]
    cells = np.repeat(np.arange(len(count)), count)
    pair = np.arange(cells.size) - ptr[cells]  # offset within the cell's footprint
    ix = fx.indptr[cells] + pair % dx[cells]  # x runs fastest
    iz = fz.indptr[cells] + pair // dx[cells]
    pixel = fz.indices[iz] * fx.shape[1] + fx.indices[ix]  # row-major sky index
    overlap = fx.data[ix] * fz.data[iz]  # projected cell fraction as in image.render
    pixels, cols = np.unique(pixel, return_inverse=True)
    return pixels, csr_matrix((overlap, cols, ptr), shape=(len(count), pixels.size))


def _batches(side, edges, widths):
    """Limit both the cell count and the footprint size of each worker task."""
    pixel = min(np.diff(axis).min() for axis in edges)
    for start in range(0, side.size, 4096):
        stop = min(start + 4096, side.size)
        size = side[start:stop].max() / pixel  # largest cell width in pixels
        hits = (1 + np.ceil(size)) * (1 + np.ceil(size * sum(widths)))  # upper bound per cell
        step = max(1, int(24_576 / hits))  # single oversized cells use row-wise accumulation
        for i in range(start, stop, step):
            yield slice(i, min(i + step, stop))


def _rows(fx, fz, flux):
    """Stream a very coarse AMR cell one sky row at a time."""
    for row, fraction in zip(fz.indices, fz.data):
        pixels = row * fx.shape[1] + fx.indices  # flattened indices within this sky row
        yield pixels, (fraction * fx.data[:, None]) * flux  # separable footprint times spectrum


def blocks(data, weights, edges, velocity_edges, sigma_inst=0, inclination=90, ncores=1):
    """Yield (first channel, flux per km/s [channel, height, x]) before the PSF."""
    weights, velocity, sigma, velo = lines.kinematics(data, weights, velocity_edges, sigma_inst)
    x, z = edges
    nx, nz = len(x) - 1, len(z) - 1
    widths = image._widths(inclination)
    side = np.asarray(data["size"], dtype=float) / 1000  # pc to kpc
    sx, sz = np.asarray(data["gas_x"]), np.asarray(data["gas_z"])
    if not (sx.shape == sz.shape == side.shape == weights.shape):
        raise ValueError("Supply one projected position and size per gas cell.")

    # Bound a dense result block at 32 MiB or one plane, whichever is larger.
    step = max(1, min(64, 4_194_304 // (nz * nx)))
    for start in range(0, velo.size - 1, step):
        window = velo[start:start + step + 1]  # consecutive channel boundaries
        cube = np.zeros((window.size - 1, nz * nx))

        def project(batch):
            """Multiply the sparse sky fractions by the broadened cell spectra."""
            fx = image._overlap(sx[batch], side[batch], x)
            fz = image._overlap(sz[batch], side[batch], z, widths)
            flux = lines.channels(weights[batch], velocity[batch], sigma[batch], window)
            if len(flux) == 1:
                return _rows(fx, fz, flux[0])
            pixels, footprint = _footprint(fx, fz)
            return [(pixels, footprint.T @ flux)]  # sum cells at each pixel

        for parts in map_batches(project, _batches(side, edges, widths), ncores):
            for pixels, spectra in parts:
                cube[:, pixels] += spectra.T  # deterministic reduction over batches
        cube /= np.diff(window)[:, None]  # per km/s, including unequal channel widths
        yield start, cube.reshape(-1, nz, nx)
