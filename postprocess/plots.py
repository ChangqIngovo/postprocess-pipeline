"""Reproducible figures from the pipeline FITS products alone."""

import csv
from pathlib import Path
from string import ascii_lowercase

import numpy as np
from astropy.io import fits
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

from . import cubeplot, maps
from .photometry import write_colours

STYLE = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10,
         "axes.labelsize": 11, "axes.linewidth": 0.75, "xtick.direction": "in",
         "ytick.direction": "in", "legend.frameon": False, "pdf.fonttype": 42}
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#833c91", "#AC7B00", "#30363c")


def save(fig, path):
    """Save a PDF with vector labels and a matching high-resolution PNG."""
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=220, bbox_inches="tight", pad_inches=0.07)
    fig.clear()


def axes(fig, x, y, width, height):
    """Place axes in physical inches so text sizes stay consistent across panels."""
    w, h = fig.get_size_inches()
    return fig.add_axes([x/w, y/h, width/w, height/h])  # convert inches to figure fractions


def key(fig, image, band, unit, x, y, height):
    """Label quantitative maps with a colour bar and RGB with its channel key."""
    if band == "rgb":
        ax = axes(fig, x, y, 0.8, height)
        ax.set_axis_off()
        for j, (channel, filt, colour) in enumerate(zip("RGB", "irg", ("#b32328", "#067849", "#215da7"))):
            yy = 0.5 + (1-j) * min(0.24, 0.28/height)  # evenly spaced key entries
            ax.text(0, yy, channel, color=colour, va="center", weight="bold", fontsize=11)
            ax.text(0.26, yy, r"$\leftarrow " + filt + "$", va="center", fontsize=12)
        return
    cax = axes(fig, x, y, 0.11, height)
    bar = fig.colorbar(image, cax=cax)
    if band not in ("hi", "ha"):
        bar.locator = MaxNLocator(4, min_n_ticks=2)
        bar.update_ticks()
        if band not in maps.COLOURS:
            cax.invert_yaxis()  # bright sources have smaller AB magnitudes
    cax.tick_params(labelsize=9)
    bar.set_label(unit, size=9)


def spectrum(ax, view, band):
    """Plot the full-aperture spectrum with the integrated map flux in the legend."""
    with fits.open(view.folder / f"{band}.fits") as hdus:
        flux = hdus[0].data.sum()  # sum over all pixels
        table = hdus["SPECTRUM"].data
        line = band in ("hi", "ha")
        axis = table["VELOCITY"] if line else table["WAVELENGTH"] / 1e4  # Å to µm
        units = {"hi": r"Jy km s$^{-1}$", "ha": r"erg s$^{-1}$ cm$^{-2}$"}
        label = f"{maps.LABELS[band]}   {flux:.3g} {units.get(band, 'Jy')}"
        ax.plot(axis, table["FLUX"], color=PALETTE[0 if band != "ha" else 1], lw=0.95,
                label=label, drawstyle="steps-mid" if line else "default")
    ylabels = {"hi": r"$S_\nu$ [Jy]", "ha": r"$F_v$ [erg s$^{-1}$ cm$^{-2}$ (km s$^{-1}$)$^{-1}$]"}
    ax.set_xlabel(r"$v_{\rm los}$ [km s$^{-1}$]" if line else r"$\lambda$ [$\mu$m]")
    ax.set_ylabel(ylabels.get(band, r"$F_\lambda$ [erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$]"), fontsize=9)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)  # keep the legend above the peaks
    ax.margins(x=0.01)
    ax.tick_params(which="both", top=True, right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.legend(loc="upper right", fontsize=9, borderaxespad=0.1)


def preview(view):
    """Pair each observed band with its spectrum, including optical-only selections."""
    limits = maps.bounds([view])
    w = 4.35
    h = w * (limits[3]-limits[2]) / (limits[1]-limits[0])  # equal kpc per inch
    step = h + 0.84
    fig = Figure(figsize=(11, step * len(view.bands) + 0.45))
    for row, band in enumerate(view.bands):
        bottom = 0.55 + (len(view.bands)-1-row) * step
        left = axes(fig, 0.64, bottom, w, h)
        pixels, cmap, norm, unit = maps.layer([view], band)
        im = maps.draw(left, view, band, pixels[0], limits, cmap, norm, ascii_lowercase[row])
        left.set(xlabel=r"$X$ [kpc]", ylabel=r"$h$ [kpc]")
        if row == 0:
            left.set_title(rf"Inclination  $i={view.angle:g}^\circ$")
        key(fig, im, band, unit, 5.09, bottom, h)
        right = axes(fig, 6.65, bottom, 4.15, h)
        spectrum(right, view, band)
    save(fig, view.folder / "preview")


def profiles(fig, views, lines, width):
    """Compare line shapes on a shared velocity range without changing FITS fluxes."""
    span = max(abs(fits.getdata(v.folder / f"{b}.fits", "SPECTRUM")["VELOCITY"]).max()
               for b in lines for v in views)
    w = (width - 0.8 * (len(lines)-1)) / len(lines)
    for j, band in enumerate(lines):
        ax = axes(fig, 0.65 + j * (w+0.8), 0.50, w, 1.6)
        for col, view in enumerate(views):
            t = fits.getdata(view.folder / f"{band}.fits", "SPECTRUM")
            profile = t["FLUX"] / (t["FLUX"].max() or 1)  # shape comparison only
            ax.plot(t["VELOCITY"], profile, color=PALETTE[col % len(PALETTE)], lw=1.25,
                    ls=("-", "--", "-.", ":")[col % 4], label=f"{view.angle:g}°")
        ax.set(xlim=(-span, span), ylim=(0, 1.40), ylabel=maps.LABELS[band] + " / peak",
               xlabel=r"$v_{\rm los}$ [km s$^{-1}$]")
        ax.tick_params(top=True, right=True)
        ax.legend(loc="upper center", ncol=min(len(views), 5), columnspacing=0.9,
                  handlelength=1.9, handletextpad=0.4, fontsize=9)


def plate(views, bands, path, lines=()):
    """Compare maps with common spatial and intensity scales in each row."""
    x0, x1, y0, y1 = limits = maps.bounds(views)
    n = len(views)
    w = max(2.45, 8.4 / n) if n > 1 else 4.7
    h = w * (y1-y0) / (x1-x0)  # equal aspect ratio, even for thin discs
    if h < 1.35:
        h = 1.35
        mid = (y0 + y1) / 2
        half = h * (x1 - x0) / (2*w)  # extra margin for the physical scale and labels
        limits = (x0, x1, mid - half, mid + half)
    gap = 0.09
    width = n * (w + gap) - gap
    base = 2.88 if lines else 0.52
    fig = Figure(figsize=(width + 1.85, base + len(bands)*(h+gap) + 0.28))
    for row, band in enumerate(bands):
        pixels, cmap, norm, unit = maps.layer(views, band)
        bottom = base + (len(bands)-1-row)*(h+gap)
        for col, view in enumerate(views):
            ax = axes(fig, 0.65 + col * (w+gap), bottom, w, h)
            index = row*n + col
            tag = ascii_lowercase[index] if len(bands)*n <= 26 else str(index+1)
            im = maps.draw(ax, view, band, pixels[col], limits, cmap, norm, tag)
            if row == 0:
                ax.set_title(rf"$i={view.angle:g}^\circ$", fontsize=13, pad=6)
            if col == 0:
                ax.set_ylabel(r"$h$ [kpc]")
            if row == len(bands)-1:
                ax.set_xlabel(r"$X$ [kpc]")
            ax.tick_params(labelleft=col == 0, labelbottom=row == len(bands)-1)
        key(fig, im, band, unit, 0.76+width, bottom, h)
    if lines:
        profiles(fig, views, lines, width)
    save(fig, path)


def plot(folder):
    """Replot a single observation or an entire inclination run from existing FITS."""
    folder = Path(folder)
    paths = [d for d in folder.glob("i*") if d.is_dir() and any(d.glob("*.fits"))]
    views = sorted([maps.read(d) for d in paths or [folder]], key=lambda v: v.angle)
    common = [b for b in views[0].bands if all(b in v.bands for v in views)]
    if not common:
        raise ValueError("No shared bands for the requested views")
    optical = [b for b in "gri" if b in common]
    colours = [pair for pair in maps.COLOURS if pair[0] in optical and pair[-1] in optical]
    rgb = ["rgb"] if len(optical) == 3 else []
    with rc_context(STYLE):
        rows = []
        for v in views:
            print(f"{v.angle:g} deg    " + " ".join(v.bands))
            totals = write_colours(v.folder, v.bands)
            rows.append({"inclination_deg": v.angle, **totals})
            preview(v)
            cubeplot.plot(v)
        if not optical:
            print("No common SDSS bands. Use --bands visible or --bands all to generate g, r and i.")
        if colours:
            with (folder / "colours.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["inclination_deg", *colours],
                                        extrasaction="ignore", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        if optical:
            plate(views, rgb + optical + colours, folder / "optical")
        if len(views) > 1:
            lines = [b for b in ("hi", "ha") if b in common]
            near = [b for b in ("J", "H", "Ks") if b in common]
            panels = (rgb or optical) + colours[:1] + lines + (near[-1:] if lines else near)
            plate(views, panels, folder / "inclinations", lines)
