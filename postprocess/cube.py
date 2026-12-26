"""Stream spatially resolved spectra to FITS, one spectral block at a time."""

from contextlib import closing, contextmanager
from shutil import disk_usage

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter


def _header(spatial, axis, unit):
    """Copy both projected axes and describe the spectral axis in FITS order."""
    h = spatial.copy()
    h["BITPIX"] = -32  # single precision on disk, double precision during projection
    h["NAXIS"] = 3
    h.set("NAXIS3", len(axis), after="NAXIS2")
    h["BUNIT"] = (unit, "Spectral flux density per spatial pixel")
    h["CRPIX3"] = 1.0  # FITS is one-based
    # Reserve both cards so the final checksum never grows the primary header.
    h["CHECKSUM"] = "0" * 16
    h["DATASUM"] = "0"
    if "DV" in h:
        h["CTYPE3"] = "VELO"
        h["CNAME3"] = "Receding velocity in the galaxy frame"
        h["CUNIT3"] = "km/s"
        h["CRVAL3"] = float(axis[0])  # centre of the first channel
        h["CDELT3"] = h["DV"]
    else:
        # The SSP samples and filter knots are irregular. Greisen et al. arXiv:astro-ph/0507293.
        h["CTYPE3"] = "WAVE-TAB"
        h["CUNIT3"] = "Angstrom"
        h["CRVAL3"] = h["CDELT3"] = 1.0  # one-based index into the coordinate array
        h["PS3_0"], h["PS3_1"] = "WCS-TAB", "WAVELENGTH"
        h["PV3_1"], h["PV3_3"] = 1, 1  # table version and coordinate component
    return h


def _wavelengths(axis):
    """Store the native wavelength vector as one FITS lookup-table row."""
    col = fits.Column(name="WAVELENGTH", unit="Angstrom", format=f"{len(axis)}D",
                      dim=f"(1,{len(axis)})", array=axis[None, :, None])
    table = fits.BinTableHDU.from_columns([col], name="WCS-TAB")
    table.header["EXTVER"] = 1
    return table


def _accumulate(maps, planes, velocity):
    """Update the intensity, weighted mean and central sum in channel order."""
    total, mean, scatter = maps
    for v, plane in zip(velocity, planes):
        # Online weighted form of Ott et al. arXiv:1208.3737, Sec. 4.3.
        total += plane  # all channels have the same width
        mean[plane < 0] = np.nan  # emission moments are undefined for absorption spectra
        delta = v - mean  # offset from the preceding mean, km/s
        mean += np.divide(delta * plane, total, out=np.zeros_like(mean), where=total > 0)
        scatter += plane * delta * (v - mean)  # intensity-weighted central sum


def _moments(maps, header):
    """Return integrated intensity, velocity centroid and observed dispersion."""
    total, mean, scatter = maps
    valid = total > 0
    mean[~valid] = np.nan
    dispersion = np.divide(scatter, total, out=np.full_like(total, np.nan), where=valid)
    dispersion = np.sqrt(np.maximum(dispersion, 0))  # Ott et al. arXiv:1208.3737, Sec. 4.3.3
    moment0 = total * header["DV"]  # channel integral, Ott et al. Sec. 4.3.1
    result = []
    for i, pixels in enumerate((moment0, mean, dispersion)):
        hdu = fits.ImageHDU(pixels, header=header.copy(), name=f"MOMENT{i}")
        if i:
            hdu.header["BUNIT"] = ("km/s", "NaN for empty or absorbing pixels")
        result.append(hdu)
    return result


def _check(actual, reference, name, amplitude=0.0):
    """Allow float32 rounding in bright channels and negligible tails."""
    # Rounding scales with the absolute contributions when absorption cancels emission.
    tolerance = np.max(np.abs(reference)) * 1e-11 + np.finfo(np.float32).eps * amplitude
    if not np.allclose(actual, reference, rtol=2e-6, atol=tolerance):
        raise ValueError(f"{name} disagrees with the integrated observation")


@contextmanager
def _writing(target, angle, stage):
    """Keep the file and write stage when NumPy reports only a byte count."""
    try:
        yield
    except OSError as exc:
        raise OSError(f"{angle:g} deg, {target}, {stage}: {exc}") from exc


def write(path, blocks, sigma):
    """Write the cube beside a band FITS file and check its spatial integral."""
    target = path.with_name(path.stem + "_cube.fits")
    with fits.open(path) as source:
        spatial = source[0].header.copy()
        spectrum = source["SPECTRUM"].copy()
        pixels = source[0].data.copy()
    for key in ("CHECKSUM", "DATASUM"):
        spatial.remove(key, ignore_missing=True)
    axis = spectrum.data.field(0)
    h = _header(spatial, axis, spectrum.header["TUNIT2"])
    angle = h["INCLIN"]
    shape = (len(axis), *pixels.shape)  # [channel, sky height, x]
    needed = 4 * len(axis) * pixels.size  # bytes in the float32 primary array
    print(f"{angle:g} deg    Writing {target} {shape} ({needed:,} data bytes)", flush=True)
    if needed > disk_usage(target.parent).free:
        raise ValueError(f"insufficient space for {target} ({needed:,} bytes before extensions)")
    maps = np.zeros((3, *pixels.shape)) if "DV" in h else None
    summed = np.empty(len(axis))
    transfer = h.get("HIMODEL") == "transfer"
    absolute_flux = np.empty_like(summed) if transfer else 0.0
    absolute_map = np.zeros_like(pixels) if transfer else 0.0
    count = 0
    with _writing(target, angle, "streaming channels"), closing(fits.StreamingHDU(str(target), h)) as stream:
        for start, block in blocks:
            stop = start + len(block)
            if start != count or stop > len(axis) or block.shape[1:] != pixels.shape:
                raise ValueError(f"invalid spectral block in {target.name}")
            if sigma:
                # One common PSF per spatial plane. The line kernel already includes the LSF.
                gaussian_filter(block, (0, sigma, sigma), mode="constant", truncate=5, output=block)
            planes = np.ascontiguousarray(block, dtype=np.float32)
            if not np.isfinite(planes).all():
                raise ValueError(f"non-finite spectral pixels in {target.name}")
            summed[start:stop] = planes.sum(axis=(1, 2), dtype=float)  # full aperture
            if transfer:
                amplitude = np.abs(planes)
                absolute_flux[start:stop] = amplitude.sum(axis=(1, 2), dtype=float)
                absolute_map += amplitude.sum(axis=0, dtype=float) * h["DV"]
            if maps is not None:
                _accumulate(maps, planes, axis[start:stop])
            stream.write(planes)
            count = stop
        if count != len(axis) or not stream.writecomplete:
            raise ValueError(f"incomplete cube in {target.name}")

    _check(summed, spectrum.data["FLUX"], target.name, absolute_flux)
    extensions = [spectrum]
    if maps is None:
        extensions.append(_wavelengths(axis))
    else:
        moments = _moments(maps, spatial)
        _check(moments[0].data, pixels, "Moment 0", absolute_map)
        extensions.extend(moments)

    # Adding an extension in update mode makes Astropy rewrite the entire cube.
    # Update only the reserved header cards, then append the small extensions.
    with _writing(target, angle, "primary checksum"), fits.open(target, mode="update", memmap=True) as hdus:
        hdus[0].add_checksum()
    with _writing(target, angle, "appending extensions"), fits.open(target, mode="append") as hdus:
        for hdu in extensions:
            hdu.add_checksum()
            hdus.append(hdu)
    return {"file": target.name, "shape": shape, "unit": h["BUNIT"], "bytes": target.stat().st_size}
