"""Integrate piecewise constant V-band extinction from each source to the observer."""

import numpy as np

from .parallel import check_cores, map_batches
from .view import direction


def _fields(data, names):
    """Require aligned finite vectors, retaining double precision for geometry."""
    arrays = []
    for name in names:
        if name not in data:
            raise ValueError(f"Missing {name} for foreground extinction.")
        a = np.asarray(data[name])
        if a.ndim != 1 or not a.size or (arrays and a.shape != arrays[0].shape):
            raise ValueError(f"{name} must be a nonempty aligned 1D array.")
        if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            raise ValueError(f"{name} must be finite and real.")
        arrays.append(a.astype(float, copy=False))
    return arrays


def validate(data):
    """Check a complete cubic mesh and return spacing, origin, row indices and shape."""
    size, rate, *xyz = _fields(data, ["size", "av_per_pc", "gas_x", "gas_y", "gas_z"])
    if size[0] <= 0 or not np.all(size == size[0]):
        raise ValueError("Foreground extinction requires a uniform positive cell size.")
    if np.any(rate < 0):
        raise ValueError("av_per_pc must be non-negative.")

    step = size[0] / 1000  # pc to kpc
    shape, origin, indices = [], [], []
    for coord in xyz:
        axis, cells = np.unique(coord, return_inverse=True)
        # Test every centre against the lattice to avoid accumulating spacing errors.
        lower = (axis[0] + axis[-1] - len(axis) * step) / 2  # lower face in kpc
        expected = lower + (np.arange(len(axis)) + 0.5) * step  # cell centres
        tol = min(0.01 * step, 2 * np.finfo("f4").eps * max(abs(axis).max(), step))
        if not np.allclose(axis, expected, rtol=0, atol=tol):
            raise ValueError("Gas positions must follow a regular grid with spacing size.")
        shape.append(len(axis))
        origin.append(lower)
        indices.append(cells)
    if np.prod(shape) != size.size:
        raise ValueError("Foreground extinction requires a complete Cartesian gas grid.")
    if np.unique(np.ravel_multi_index(indices, shape)).size != size.size:
        raise ValueError("Expected a complete Cartesian gas grid without duplicate cells.")
    return size[0], np.array(origin), tuple(indices), tuple(shape)


def _trace(dust, pos, direction):
    """Trace a batch towards negative LOS in units of the grid spacing."""
    av = np.zeros(pos.shape[1])
    start = np.zeros_like(av)
    end = np.full_like(av, np.inf)
    for coord, speed, n in zip(pos, direction, dust.shape):
        if speed == 0:
            end[(coord < 0) | (coord >= n)] = 0  # parallel rays use half-open cells
        else:
            start = np.maximum(start, (coord - n) / speed)  # entry from outside
            end = np.minimum(end, coord / speed)  # exit through a lower face

    active = np.flatnonzero(start < end)  # exclude misses and foreground stars
    t = start[active]
    entry = pos[:, active] - direction[:, None] * t  # ray position at entry
    ix, iy, iz = np.clip(np.floor(entry).astype(int), 0, np.array(dust.shape)[:, None] - 1)
    _, dy, dz = direction
    while active.size:
        ty = (pos[1, active] - iy) / dy if dy else np.inf  # distance to next y face
        tz = (pos[2, active] - iz) / dz if dz else np.inf  # distance to next z face
        face = np.minimum(ty, tz)
        av[active] += dust[ix, iy, iz] * np.maximum(face - t, 0)
        # Sum (dA_V/ds) Δs over foreground segments, Edenhofer et al. arXiv:2308.01295, Eq. 8.
        iy -= ty <= tz  # advance both indices at a corner
        iz -= tz <= ty
        keep = (iy >= 0) & (iz >= 0)
        active, t = active[keep], face[keep]
        ix, iy, iz = ix[keep], iy[keep], iz[keep]
    return av


def _rays(dust, pos, los, ncores):
    """Trace independent batches and keep the input order of the emitters."""
    step = 16_384  # cap temporary face-crossing arrays per worker

    def trace(start):
        """Return a single batch of extinction values in magnitudes."""
        batch = slice(start, start + step)
        return batch, _trace(dust, pos[:, batch], los)

    av = np.empty(pos.shape[1])
    for batch, values in map_batches(trace, range(0, av.size, step), ncores):
        av[batch] = values
    return av


def _gas(dust, los, ncores):
    """All cell centres cross the same sequence of faces until a box boundary."""
    _, dy, dz = map(float, los)
    nx, ny, nz = dust.shape
    path = []
    y = z = t = 0
    while y < ny and z < nz:
        ty = (y + 0.5) / dy if dy else np.inf  # distance to next y face, in cell widths
        tz = (z + 0.5) / dz if dz else np.inf  # distance to next z face
        face = min(ty, tz)
        path.append((y, z, face - t))  # foreground offset and segment length
        y += ty <= tz  # advance both indices at a corner
        z += tz <= ty
        t = face

    step = max(1, 65_536 // (ny * nz))  # independent x slabs, ~512 KiB or one plane

    def slab(start):
        """Sum only the emitters whose sightline still lies inside the mesh."""
        rows = slice(start, start + step)
        block = dust[rows]
        av = np.zeros_like(block)
        for y, z, length in path:
            av[:, y:, z:] += block[:, :ny-y, :nz-z] * length
            # Foreground (dA_V/ds) Δs, Edenhofer et al. arXiv:2308.01295, Eq. 8.
        return rows, av

    result = np.empty_like(dust)
    for rows, av in map_batches(slab, range(0, nx, step), ncores):
        result[rows] = av
    return result


def _foreground(dust, axis):
    """Sum through the near face of each cell, excluding the cell itself."""
    near = np.empty_like(dust)
    front = np.moveaxis(near, axis, 0)
    front[0] = 0  # the observer is on the negative side of the mesh
    np.cumsum(np.moveaxis(dust, axis, 0)[:-1], axis=0, out=front[1:])
    return near


def _stars(dust, near, pos, axis):
    """Add the fraction of the host cell in front of each star on an axial ray."""
    shape = np.array(dust.shape)[:, None]
    inside = (pos >= 0) & (pos < shape)  # half-open boundaries across the sky
    inside[axis] = True  # clip depths of foreground and background stars instead
    clipped = np.clip(pos, 0, shape)
    cells = np.minimum(clipped.astype(int), shape - 1)  # far boundary belongs to final cell
    depth = clipped[axis] - cells[axis]  # foreground fraction within that cell
    indices = tuple(cells)
    av = near[indices] + depth * dust[indices]  # Edenhofer et al. arXiv:2308.01295, Eq. 8
    return np.where(inside.all(axis=0), av, 0.0)


def columns(data, inclination, gas, stars, ncores=1):
    """Return foreground gas_av and/or star_av in magnitudes, in input row order."""
    check_cores(ncores)
    los = np.array([0, *direction(inclination)])  # receding unit vector
    size, origin, indices, shape = validate(data)
    dust = np.empty(shape)
    dust[indices] = np.asarray(data["av_per_pc"], dtype=float) * size  # mag per cell width
    result = {}
    if inclination in (0, 90):
        axis = 2 if inclination == 0 else 1  # observer at negative z or y
        near = _foreground(dust, axis)
        if gas:
            result["gas_av"] = near[indices] + 0.5 * dust[indices]  # half the emitting cell
    elif gas:
        result["gas_av"] = _gas(dust, los, ncores)[indices]  # restore snapshot order
    if stars:
        xyz = _fields(data, ["star_x", "star_y", "star_z"])
        pos = (np.array(xyz) - origin[:, None]) * (1000 / size)  # kpc to cell widths
        if inclination in (0, 90):
            result["star_av"] = _stars(dust, near, pos, axis)
        else:
            result["star_av"] = _rays(dust, pos, los, ncores)
    return result
