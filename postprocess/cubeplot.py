"""Velocity moments and spatially resolved line profiles from saved gas cubes."""

from string import ascii_lowercase

import numpy as np
from astropy.io import fits
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

from . import maps

SPEED = r"km s$^{-1}$"


def _positions(flux):
    """Pick the brightest pixel at the 20th and 80th percentiles of flux along X."""
    total = np.cumsum(flux.sum(axis=0, dtype=float))  # cumulative flux along X
    if not total[-1]:
        return []
    columns = np.searchsorted(total, total[-1] * np.array([0.2, 0.8]))
    return [(int(flux[:, x].argmax()), x) for x in np.unique(columns)]


def _profiles(ax, sky, view, band, hdus, flux):
    """Mark the sampled sightlines and read just their spectra from the cube."""
    from .plots import PALETTE

    header = hdus[0].header
    channels = np.arange(header["NAXIS3"] + 1) + 0.5  # FITS first sample starts at 0.5
    velocity = header["CRVAL3"] + (channels - header["CRPIX3"]) * header["CDELT3"]  # km/s
    x0, x1, y0, y1 = view.extent
    points = _positions(abs(flux))
    for j, (y, x) in enumerate(points):
        pos = (x0 + (x + 0.5) * (x1-x0) / flux.shape[1], y0 + (y + 0.5) * (y1-y0) / flux.shape[0])
        # Map the centre of the sampled pixel to projected kpc.
        name = "AB"[j]
        sky.text(*pos, name, ha="center", va="center", color="white", fontsize=8,
                 bbox=dict(boxstyle="circle,pad=0.18", fc=PALETTE[j], ec="white", lw=0.8))
        ax.stairs(hdus[0].data[:, y, x], velocity, color=PALETTE[j],
                  ls=("-", "--")[j], lw=1.25, label=f"{name}   [{y}, {x}]")
    if points:
        ax.legend(loc="upper right", fontsize=9, title="Pixel [row, column]", title_fontsize=9)
    else:
        ax.text(0.5, 0.5, "No emission", ha="center", va="center", transform=ax.transAxes)
    unit = "Jy" if band == "hi" else r"erg s$^{-1}$ cm$^{-2}$ / (km s$^{-1}$)"
    ax.set(xlabel=rf"$v_{{\rm los}}$ [{SPEED}]", ylabel=f"Flux density [{unit}]")
    ax.set_xlim(velocity[0], velocity[-1])
    low, high = ax.get_ylim()
    ax.set_ylim(min(0, low), high * 1.6)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(top=True, right=True)


def plot(view):
    """Plot available gas cube extensions in a common physical frame."""
    from .plots import axes, save

    bands = [b for b in ("hi", "ha") if (view.path(b + "_cube")).is_file()]
    if not bands:
        return
    x0, x1, y0, y1 = maps.bounds([view])
    width = 2.65  # panel width in inches
    height = max(1.6, width * (y1-y0) / (x1-x0))  # leave room for labels on thin discs
    edge = (y0+y1)/2 - 0.5 * height * (x1-x0) / width  # equal map aspect ratio
    limits = (x0, x1, edge, y0 + y1 - edge)
    step = height + 1.37
    fig = Figure(figsize=(12.65, step * len(bands) + 0.31))
    titles = ("Integrated surface brightness", "Mean velocity", "Velocity dispersion")
    for i, band in enumerate(bands):
        bottom = 0.99 + step * (len(bands) - 1 - i)
        with fits.open(view.path(band + "_cube")) as hdus:
            m0, m1, m2 = [hdus[f"MOMENT{j}"].data for j in range(3)]
            m0 = np.where(np.isfinite(m0), m0, 0)
            peak = np.max(abs(m0)) or 1.0
            mask = abs(m0) <= peak * 1e-4  # suppress faint wings in the display only
            vmax = np.max(np.abs(m1[~mask & np.isfinite(m1)]), initial=1.0)
            smax = np.max(m2[~mask & np.isfinite(m2)], initial=1.0)
            scale = peak / view.area
            signed = np.any(m0 < 0)
            norm = Normalize(-scale, scale) if signed else LogNorm(1e-4 * scale, scale)
            norms = norm, Normalize(-vmax, vmax), Normalize(0, smax)
            units = (r"Jy km s$^{-1}$" if band == "hi" else r"erg s$^{-1}$ cm$^{-2}$") + r" arcsec$^{-2}$"
            palette = "inferno" if band == "hi" else "magma"
            palettes = ("RdBu_r" if signed else palette, "RdBu_r", "viridis")
            for j, values in enumerate((m0 / view.area, m1, m2)):  # per square arcsecond for M0
                left = 0.65 + (width + 0.18) * j
                ax = axes(fig, left, bottom, width, height)
                tag = ascii_lowercase[4*i+j]
                im = maps.draw(ax, view, band, np.ma.array(values, mask=mask), limits, palettes[j], norms[j], tag)
                ax.set_title(titles[j], fontsize=11)
                ax.set_xlabel(r"$X$ [kpc]", labelpad=1)
                ax.tick_params(labelleft=j == 0)
                if j == 0:
                    sky = ax
                    ax.set_ylabel(r"$h$ [kpc]")
                cax = axes(fig, left, bottom - 0.55, width, 0.09)
                bar = fig.colorbar(im, cax=cax, orientation="horizontal")
                bar.set_label(units if j == 0 else SPEED, fontsize=9, labelpad=1)
                cax.tick_params(labelsize=9)
            ax = axes(fig, 9.65, bottom - 0.43, 2.9, height + 0.43)
            ax.set_title(rf"({ascii_lowercase[4*i+3]})  {maps.LABELS[band]}    $i={view.angle:g}^\circ$",
                         loc="right", fontsize=11)
            _profiles(ax, sky, view, band, hdus, m0)
    folder = view.folder.parent / "png" if view.prefix else view.folder
    folder.mkdir(exist_ok=True)
    save(fig, folder / (view.prefix + "moments"))
