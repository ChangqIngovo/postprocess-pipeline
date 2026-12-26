"""FITS images and physical spectra."""

from astropy.io import fits

from .lines import HA_REST_AA, HA_REST_HZ
from .view import direction


def write(path, band, pixels, edges, axis, density, response, args):
    """Place the spatial map and its full-aperture spectrum in one FITS file."""
    line = band in ("hi", "ha")
    image_unit = {"hi": "Jy km s-1", "ha": "erg s-1 cm-2", "xray": "erg s-1 cm-2"}.get(band, "Jy")
    spec_unit = {"hi": "Jy", "ha": "erg s-1 cm-2 / (km s-1)"}.get(band, "erg s-1 cm-2 Angstrom-1")
    primary = fits.PrimaryHDU(pixels)
    h = primary.header
    if getattr(args, "target", None):
        h["OBJECT"] = args.target
        h["MODEL"] = args.model
    h["BAND"] = band
    h["BUNIT"] = (image_unit, "Flux integrated over each pixel")
    h["DISTMPC"] = (args.distance, "Distance in Mpc")
    h["PSFSEC"] = (args.beam, "Gaussian FWHM in arcsec")
    h["PIXPC"] = (args.map_pixel_pc, "Map pixel width in pc")
    h["PSFPC"] = (args.beam_pc, "Gaussian FWHM in pc")
    if line or band == "xray":
        h["DXMINPC"] = (args.cell_min_pc, "Smallest input gas cell width in pc")
        h["DXMAXPC"] = (args.cell_max_pc, "Largest input gas cell width in pc")
    h["DUST"] = args.dust and band not in ("hi", "xray")
    angle = args.inclination
    h["INCLIN"] = (angle, "Degrees from face-on")
    h["LOS"] = {0: "+z", 90: "+y"}.get(angle, "+y sin(i) +z cos(i)")
    h["LOSY"], h["LOSZ"] = direction(angle)  # receding line-of-sight vector in y,z
    h["PROFILE"] = args.profile
    if args.stellar_z is not None and not line and band != "xray":
        h["ZASSUME"] = (args.stellar_z, "Assumed stellar metal mass fraction")
    for i, (coord, values) in enumerate(zip(("X", "Z" if angle == 90 else "SKYH"), edges), start=1):
        h[f"CTYPE{i}"] = coord
        h[f"CUNIT{i}"] = "kpc"
        h[f"CRPIX{i}"] = 1.0
        h[f"CRVAL{i}"] = (values[0] + values[1]) / 2  # centre of first FITS pixel
        h[f"CDELT{i}"] = values[1] - values[0]  # kpc per pixel
    if band == "xray":
        h["EMIN"] = (0.5, "Lower energy in keV")
        h["EMAX"] = (2.0, "Upper energy in keV")
        h["XMODEL"] = args.xray_model
        primary.writeto(path, checksum=True)
        return {"flux": float(pixels.sum()), "unit": image_unit, "energy_keV": [0.5, 2.0]}
    if line:
        h["RESTFRQ"] = (1420405751.77 if band == "hi" else HA_REST_HZ, "Line rest frequency in Hz")
        if band == "ha":
            h["RESTWAV"] = (HA_REST_AA * 1e-10, "SDSS H-alpha vacuum wavelength in m")
        h["DV"] = (args.dv, "Channel width in km/s")
        h["LSFSIG"] = (args.sigma, "Instrumental sigma in km/s")
    else:
        h["SSP"] = args.library
        if args.profile == "disk":
            h["STARMODE"] = args.stellar_mode
            h["NEWSTARS"] = (True, "Only stars formed during the run")
        if args.stellar_mode == "resolved":
            h["IMF"] = "Chabrier 2005 system"
            h["IMFMIN"] = (0.08, "Minimum stellar mass in Msun")
            h["IMFMAX"] = (120., "Maximum stellar mass in Msun")
            h["MINDIV"] = (args.individual_mass, "Single-star threshold in Msun")
    name, unit = ("VELOCITY", "km s-1") if line else ("WAVELENGTH", "Angstrom")
    columns = [fits.Column(name=name, unit=unit, format="D", array=axis),
               fits.Column(name="FLUX", unit=spec_unit, format="D", array=density)]
    if not line:
        columns.append(fits.Column(name="RESPONSE", format="D", array=response))
    table = fits.BinTableHDU.from_columns(columns, name="SPECTRUM")
    fits.HDUList([primary, table]).writeto(path, checksum=True)
    return {"flux": float(pixels.sum()), "unit": image_unit, "samples": len(axis)}
