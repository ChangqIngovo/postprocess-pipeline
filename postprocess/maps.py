"""Physical image scales and common display limits for mock observations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from matplotlib import patheffects
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

from . import demo
from .inputs import BANDS
from .photometry import rgb

LABELS = {"xray": "X-ray  0.5–2 keV  (free–free)", "hi": "H I  21 cm", "ha": r"H$\alpha$", "rgb": r"SDSS $gri$",
          "g-r": r"$g-r$", "r-i": r"$r-i$", "Ks": r"2MASS $K_{\rm s}$"}
LABELS.update({b: "SDSS $" + b + "$" for b in "gri"})
LABELS.update({b: "2MASS $" + b + "$" for b in "JH"})
COLOURS = ("g-r", "r-i")


@dataclass
class View:
    """One pipeline directory with a common physical grid and viewing direction."""

    folder: Path
    bands: list
    angle: float
    extent: tuple
    area: float
    prefix: str = ""
    caption: str = ""
    model: str = ""

    def path(self, band):
        """Locate one FITS product in either a flat or a per-view folder."""
        return self.folder / f"{self.prefix}{band}.fits"

    def surface(self, band):
        """Convert per-pixel flux to flux per square arcsecond."""
        return fits.getdata(self.path(band), 0) / self.area  # angular pixel area


def read(folder, prefix=""):
    """Read viewing geometry from the linear FITS axes, including offset grids."""
    bands = [b for b in BANDS if (folder / f"{prefix}{b}.fits").is_file()]
    if not bands:
        raise ValueError(f"No pipeline FITS images in {folder}")
    h = fits.getheader(folder / f"{prefix}{bands[0]}.fits")
    extent = []
    for j in (1, 2):
        start = h[f"CRVAL{j}"] + (0.5 - h[f"CRPIX{j}"]) * h[f"CDELT{j}"]  # first pixel edge
        extent.extend([start, start + h[f"CDELT{j}"] * h[f"NAXIS{j}"]])  # last pixel edge, kpc
    arcsec = np.rad2deg(1.0) * 3600 / (1000 * h["DISTMPC"])  # arcsec per projected kpc
    area = abs(h["CDELT1"] * h["CDELT2"]) * arcsec**2  # square arcseconds per pixel
    caption = f"{h['OBJECT']}   ·   {h['DISTMPC']:g} Mpc" if h.get("OBJECT") else ""
    return View(folder, bands, h.get("INCLIN", 90), tuple(extent), area, prefix, caption,
                h.get("MODEL", ""))


def caption(views):
    """Label only sets that share one target and distance."""
    titles = {v.caption for v in views}
    return titles.pop() if len(titles) == 1 else ""


def bounds(views):
    """Use the union of map footprints and keep sky coordinates isotropic."""
    x0, x1, y0, y1 = np.array([v.extent for v in views]).T
    width = x1.max() - x0.min()
    height = y1.max() - y0.min()
    x = (x1.max() + x0.min()) / 2  # midpoint of combined sky footprint
    y = (y1.max() + y0.min()) / 2
    w, h = max(width, height * 0.65), max(height, width * 0.29)  # space for annotations
    return (x - w/2, x + w/2, y - h/2, y + h/2)


def line_scale(band, values):
    """Share a colour scale across maps, channels or position-velocity slices."""
    if band == "hi" and any(f.min() < 0 for f in values):
        limit = max(abs(f).max() for f in values)
        return "RdBu_r", Normalize(-limit, limit)
    peak = max(f.max() for f in values) or 1
    decades = 3.5 if band == "hi" else 5.0  # line display range in dex
    return "inferno" if band == "hi" else "magma", LogNorm(peak / 10**decades, peak)


def layer(views, band):
    """Return one image per angle and one quantitative colour scale per row."""
    if band == "rgb":
        triplets = [[view.surface(b) for b in "gri"] for view in views]
        means = np.concatenate([np.mean(t, axis=0).ravel() for t in triplets])
        valid = means[np.isfinite(means) & (means > 0)]
        white = np.percentile(valid, 99.8) if valid.size else 1  # shared white for Lupton stretch
        return [rgb(*t, white) for t in triplets], None, None, ""
    if band in COLOURS:
        maps = [fits.getdata(v.path(band), 0).copy() for v in views]
        for b in (band[0], band[-1]):
            fluxes = [v.surface(b) for v in views]
            floor = max(f.max() for f in fluxes) * 1e-4  # mask faint PSF wings in figures only
            for m, flux in zip(maps, fluxes):
                m[flux <= floor] = np.nan
        finite = np.concatenate([m[np.isfinite(m)] for m in maps])
        low, high = np.percentile(finite, [0.2, 99.8]) if finite.size else (-0.5, 1)
        low, high = np.floor(low * 10) / 10, np.ceil(high * 10) / 10  # limits in 0.1 mag steps
        return maps, "RdYlBu_r", Normalize(low, max(low + 0.1, high)), "AB colour  [mag]"
    fluxes = [v.surface(band) for v in views]
    if band in ("hi", "ha"):
        unit = r"Jy km s$^{-1}$ arcsec$^{-2}$" if band == "hi" else r"erg s$^{-1}$ cm$^{-2}$ arcsec$^{-2}$"
        return fluxes, *line_scale(band, fluxes), unit
    peak = max(f.max() for f in fluxes) or 1
    if band == "xray":
        return fluxes, "viridis", LogNorm(peak / 1e4, peak), r"erg s$^{-1}$ cm$^{-2}$ arcsec$^{-2}$"
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = [-2.5 * np.log10(f / 3631.0) for f in fluxes]  # AB mag/arcsec², Hogg arXiv:2206.00989
    bright = np.floor(-2.5 * np.log10(peak / 3631.0))  # round the bright end outwards
    return mu, "magma_r", Normalize(bright, bright + 9), r"AB mag arcsec$^{-2}$"


def scale(ax, width):
    """Choose a round physical length and draw it in the lower left of a map."""
    base = 10.0 ** np.floor(np.log10(width / 5))  # decade near one fifth of the field
    length = max(n * base for n in (1, 2, 5) if n * base <= width / 5 + 1e-14)
    label = f"{length:g} kpc" if length >= 1 else f"{length*1000:g} pc"
    end = 0.065 + length / width  # frame fraction spanned by the ruler
    ax.plot([0.065, end], [0.08, 0.08], transform=ax.transAxes, color="white", lw=1.5)
    ax.text(end + 0.025, 0.08, label, va="center", color="white", transform=ax.transAxes,
            fontsize=9, bbox=dict(facecolor="black", edgecolor="none", alpha=0.5, pad=0.5))


def earth(ax):
    """Mark the Sun as a proxy for Earth at the resolution of the Milky Way mock."""
    xy = (demo.R_SUN, 0)  # The inclination rotates about +x, leaving the Sun on the midplane.
    colour = "#6defff"
    outline = [patheffects.withStroke(linewidth=2.3, foreground="black")]
    ax.plot(*xy, marker="o", ms=6.5, mfc="none", mec=colour, mew=1.2, path_effects=outline)
    ax.annotate("Earth", xy, xytext=(0.81, 0.72), textcoords="axes fraction",
                ha="center", va="bottom", color=colour, fontsize=10, path_effects=outline,
                arrowprops=dict(arrowstyle="-", lw=0.9, color=colour, shrinkB=4.5))


def draw(ax, view, band, pixels, limits, palette, norm, tag):
    """Locate a map on the sky with labelled physical ticks and a panel ID."""
    im = ax.imshow(pixels, origin="lower", extent=view.extent, cmap=palette, norm=norm,
                   interpolation="nearest", aspect="equal")
    ax.axis(limits)
    ax.set_facecolor("black")
    ax.tick_params(axis="both", which="both", top=True, right=True, color="white")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10], prune="both"))
        axis.set_minor_locator(AutoMinorLocator(2))
    label = f"({tag})  {LABELS[band]}"
    if band in COLOURS:
        value = fits.getheader(view.path(band)).get("COLINT")
        if value is not None:
            label += f"    {value:.2f} mag (total)"
    ax.text(0.04, 0.95, label, transform=ax.transAxes,
            ha="left", va="top", color="white", fontsize=10,
            bbox=dict(facecolor="black", alpha=0.63, edgecolor="none", pad=0.8))
    scale(ax, limits[1] - limits[0])
    if band == "rgb" and view.model == demo.MODEL and view.angle in (0, 90):
        earth(ax)
    return im
