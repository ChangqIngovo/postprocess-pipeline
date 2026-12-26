"""FITS images, physical spectra and a compact visual check."""

import numpy as np
from astropy.io import fits

from .view import direction


def write(path, band, pixels, edges, axis, density, response, args):
    """Place the spatial map and its full-aperture spectrum in one FITS file."""
    line = response is None
    image_unit = {"hi": "Jy km s-1", "ha": "erg s-1 cm-2"}.get(band, "Jy")
    spec_unit = {"hi": "Jy", "ha": "erg s-1 cm-2 / (km s-1)"}.get(band, "erg s-1 cm-2 Angstrom-1")
    primary = fits.PrimaryHDU(pixels)
    h = primary.header
    h["BAND"] = band
    h["BUNIT"] = (image_unit, "Flux integrated over each pixel")
    h["DISTMPC"] = (args.distance, "Distance in Mpc")
    h["PSFSEC"] = (args.beam, "Gaussian FWHM in arcsec")
    h["DUST"] = args.dust and band != "hi"
    angle = args.inclination
    h["INCLIN"] = (angle, "Degrees from face-on")
    h["LOS"] = {0: "+z", 90: "+y"}.get(angle, "+y sin(i) +z cos(i)")
    h["LOSY"], h["LOSZ"] = direction(angle)  # receding line-of-sight vector in y,z
    h["PROFILE"] = args.profile
    if args.stellar_z is not None and not line:
        h["ZASSUME"] = (args.stellar_z, "Assumed stellar metal mass fraction")
    for i, (coord, values) in enumerate(zip(("X", "Z" if angle == 90 else "SKYH"), edges), start=1):
        h[f"CTYPE{i}"] = coord
        h[f"CUNIT{i}"] = "kpc"
        h[f"CRPIX{i}"] = 1.0
        h[f"CRVAL{i}"] = (values[0] + values[1]) / 2  # centre of first FITS pixel
        h[f"CDELT{i}"] = values[1] - values[0]  # kpc per pixel
    if line:
        h["RESTFRQ"] = (1420405751.77 if band == "hi" else 457e12, "Line rest frequency in Hz")
        h["DV"] = (args.dv, "Channel width in km/s")
        h["LSFSIG"] = (args.sigma, "Instrumental sigma in km/s")
    else:
        h["SSP"] = "BC03 Padova94 Chabrier"
    name, unit = ("VELOCITY", "km s-1") if line else ("WAVELENGTH", "Angstrom")
    columns = [fits.Column(name=name, unit=unit, format="D", array=axis),
               fits.Column(name="FLUX", unit=spec_unit, format="D", array=density)]
    if not line:
        columns.append(fits.Column(name="RESPONSE", format="D", array=response))
    table = fits.BinTableHDU.from_columns(columns, name="SPECTRUM")
    fits.HDUList([primary, table]).writeto(path, checksum=True)
    return {"flux": float(pixels.sum()), "unit": image_unit, "samples": len(axis)}


def preview(folder, bands, angle=90):
    """Draw each map and its integrated spectrum from the saved FITS data."""
    from matplotlib.figure import Figure
    from matplotlib.colors import AsinhNorm
    from matplotlib.ticker import MaxNLocator

    names = {"hi": "H I  21 cm", "ha": "Hα", "Ks": "2MASS  Ks"}
    colors = {"hi": "#256e96", "ha": "#b34036", "g": "#168576", "r": "#935531", "i": "#8e4564"}
    shape = fits.getheader(folder / f"{bands[0]}.fits")
    ratio = shape["NAXIS2"] / shape["NAXIS1"]  # image height relative to width
    height = np.clip(5 * ratio + 0.8, 2.3, 5.8)  # retain space for long spectra
    fig = Figure(figsize=(12, height * len(bands) + 0.7), layout="constrained")
    axes = fig.subplots(len(bands), 2, squeeze=False, width_ratios=[1.8 if ratio < 0.55 else 1, 1])
    ylabel = {0: "−y", 90: "z"}.get(angle, "Sky height")
    for band, (left, right) in zip(bands, axes):
        with fits.open(folder / f"{band}.fits") as hdus:
            im, h = hdus[0].data, hdus[0].header
            spec = hdus[1].data
            label = names.get(band, ("SDSS  " if band in "gri" else "2MASS  ") + band)
            bounds = []
            for i in (1, 2):
                start = h[f"CRVAL{i}"] - h[f"CDELT{i}"] / 2  # lower pixel edge, kpc
                bounds.extend([start, start + h[f"NAXIS{i}"] * h[f"CDELT{i}"]])
            peak = im.max() or 1.0
            cmap = "magma" if band != "hi" else "inferno"
            left.imshow(im, origin="lower", extent=bounds, cmap=cmap, aspect="equal",
                        norm=AsinhNorm(peak / 150, vmin=0, vmax=peak))
            left.set_title(label, loc="left", weight="bold")
            left.set_title(f"Σ = {im.sum():.4g} {h['BUNIT']}", loc="right", fontsize=10)
            left.set(xlabel="x  [kpc]", ylabel=ylabel + "  [kpc]")
            left.yaxis.set_major_locator(MaxNLocator(4))
            line = band in ("hi", "ha")
            axis = spec.field(0) if line else spec.field(0) / 1e4  # Å to µm
            scale = {"hi": 1, "ha": 1e14}.get(band, 1e13)  # display units only
            right.plot(axis, spec["FLUX"] * scale, color=colors.get(band, "#65449c"), lw=1)
            flux_label = {"hi": "Flux density  [Jy]", "ha": r"$10^{-14}$ erg s$^{-1}$ cm$^{-2}$ (km/s)$^{-1}$"}
            right.set_ylabel(flux_label.get(band, r"$10^{-13}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$"), fontsize=9)
            right.set_xlabel("Velocity  [km/s]" if line else "Wavelength  [µm]")
            right.spines[["right", "top"]].set_visible(False)
            right.set_ylim(bottom=0)
            right.margins(x=0)
            right.grid(axis="y", alpha=0.22)
    view = {0: "Face-on", 90: "Edge-on"}.get(angle, "Inclined")
    fig.suptitle(f"{view}   ·   i = {angle:g}°      /      Full-aperture spectra", weight="bold", size=15)
    fig.savefig(folder / "preview.png", dpi=145)
