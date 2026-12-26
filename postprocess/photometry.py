"""SDSS colours and a common intensity stretch for optical images."""

from pathlib import Path

import numpy as np
from astropy.io import fits


def colour(blue, red):
    """Return AB magnitude differences. Leave undefined pixels as NaN."""
    blue, red = np.asarray(blue, float), np.asarray(red, float)
    if blue.shape != red.shape:
        raise ValueError("Colour maps require matching pixel grids.")
    valid = np.isfinite(blue) & np.isfinite(red) & (blue > 0) & (red > 0)
    out = np.full(blue.shape, np.nan)
    out[valid] = -2.5 * (np.log10(blue[valid]) - np.log10(red[valid]))
    # The common AB zero point cancels, Hogg arXiv:2206.00989, Eqs. 15–16.
    return out


def integrated(blue, red):
    """Sum Jy over the entire aperture in each band before taking the colour."""
    if np.shape(blue) != np.shape(red):
        raise ValueError("The apertures must cover the same pixels.")
    value = colour(np.sum(blue, dtype=float), np.sum(red, dtype=float))
    # Hogg arXiv:2206.00989, Eq. 16 applied to total flux densities.
    return float(value) if np.isfinite(value) else None


def rgb(g, r, i, stretch):
    """Map i, r, g to RGB. Use the same positive white level across views."""
    if not np.isfinite(stretch) or stretch <= 0:
        raise ValueError("The RGB white level must be positive and finite.")
    channels = np.stack((i, r, g), axis=-1).astype(float, copy=False)
    channels[~np.isfinite(channels).all(axis=-1)] = 0
    np.maximum(channels, 0, out=channels)
    intensity = channels.mean(axis=-1, keepdims=True)  # Lupton et al. arXiv:astro-ph/0312483
    level = np.arcsinh(20 * intensity / stretch) / np.arcsinh(20)
    # Lupton et al. arXiv:astro-ph/0312483 asinh mapping, adopting a softening scale of stretch/20.
    scale = np.divide(level, intensity, out=np.zeros_like(level), where=intensity > 0)
    channels *= scale  # one common multiplier preserves the three flux ratios
    channels /= np.maximum(1, channels.max(axis=-1, keepdims=True))  # joint saturation
    return channels


def _pair(folder, blue, red, prefix):
    """Require registered pipeline maps at a common distance and resolution."""
    a, h = fits.getdata(folder / f"{prefix}{blue}.fits", 0, header=True)
    b, k = fits.getdata(folder / f"{prefix}{red}.fits", 0, header=True)
    for name, header in ((blue, h), (red, k)):
        if header.get("BAND") != name or header.get("BUNIT") != "Jy":
            raise ValueError(f"Expected {name}.fits to contain {name} flux in Jy per pixel.")
    keys = ["NAXIS1", "NAXIS2", "DISTMPC", "PSFSEC", "DUST"]
    keys += [f"{key}{axis}" for axis in (1, 2) for key in ("CTYPE", "CUNIT", "CRPIX", "CDELT", "CRVAL")]
    for key in keys:
        if key not in h or h[key] != k.get(key):
            raise ValueError(f"Incompatible {blue} and {red} images at {key}.")
    if h.get("INCLIN", 90) != k.get("INCLIN", 90):  # older files are edge-on
        raise ValueError("Mismatched INCLIN for optical images.")
    return a, b, h


def write_colours(folder, bands, prefix=""):
    """Write available g−r and r−i maps and return the full-aperture AB colours."""
    folder = Path(folder)
    totals = {}
    for blue, red in ("gr", "ri"):
        if blue not in bands or red not in bands:
            continue
        name = f"{blue}-{red}"
        target = folder / f"{prefix}{name}.fits"
        if target.exists():
            old = fits.getheader(target)
            if old.get("BAND") != name or old.get("MAGSYS") != "AB" or old.get("BUNIT") != "mag":
                raise ValueError(f"Refusing to overwrite an unrelated file at {target}.")
        a, b, h = _pair(folder, blue, red, prefix)
        totals[name] = integrated(a, b)
        h["BAND"] = name
        h["BUNIT"] = ("mag", "AB colour, NaN for invalid fluxes")
        h["MAGSYS"] = "AB"
        if totals[name] is not None:
            h["COLINT"] = (totals[name], "Full-aperture AB colour in mag")
        fits.writeto(target, colour(a, b), h, overwrite=True, checksum=True)
    return totals
