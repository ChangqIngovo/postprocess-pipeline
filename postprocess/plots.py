"""Reproducible figures from the pipeline FITS products alone."""

import csv
import re
from pathlib import Path
from string import ascii_lowercase

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from . import maps, spectra
from .photometry import write_colours

STYLE = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10,
         "axes.labelsize": 11, "axes.linewidth": 0.75, "xtick.direction": "in",
         "ytick.direction": "in", "legend.frameon": False}
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#833c91", "#AC7B00", "#30363c")


def save(fig, path):
    """Save one print-resolution PNG, with the same margins for all plates."""
    fig.savefig(path.parent / (path.name + ".png"), dpi=220, bbox_inches="tight", pad_inches=0.07)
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
    if band not in ("hi", "ha", "xray"):
        bar.locator = MaxNLocator(4, min_n_ticks=2)
        bar.update_ticks()
        if band not in maps.COLOURS:
            cax.invert_yaxis()  # bright sources have smaller AB magnitudes
    cax.tick_params(labelsize=9)
    bar.set_label(unit, size=9)


def plate(views, bands, path):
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
    base = 0.52
    fig = Figure(figsize=(width + 1.85, base + len(bands)*(h+gap) + 0.28))
    title = maps.caption(views)
    if title:
        fig.text((0.65 + width / 2) / fig.get_figwidth(), 1 + 0.12 / fig.get_figheight(),
                 title, ha="center", va="bottom", fontsize=15)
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
    save(fig, path)


def products(folder, prefix=""):
    """Find flat example files or read a legacy single-view or multi-view observation."""
    data = folder / "data" if (folder / "data").is_dir() else folder
    pattern = re.compile(re.escape(prefix) + r"(i[0-9.]+(?:e[+-]?[0-9]+)?_)(.+)\.fits")
    labels = {prefix + m[1] for f in data.glob("*.fits")
              if (m := pattern.fullmatch(f.name)) and m[2] in maps.BANDS}
    if labels:
        views = [maps.read(data, label) for label in labels]
        return views, data, data.parent / "png"
    if prefix:
        raise ValueError(f"No example FITS images with prefix {prefix} in {data}")
    paths = [d for d in data.glob("i*") if d.is_dir() and any(d.glob("*.fits"))]
    return [maps.read(d) for d in paths or [data]], data, data


def plot(folder, prefix=""):
    """Rebuild the three independent plates from FITS without recomputing the simulation."""
    views, data, png = products(Path(folder), prefix)
    views.sort(key=lambda v: v.angle)
    common = set.intersection(*(set(v.bands) for v in views))
    if not common:
        raise ValueError("No shared bands for the requested views")
    optical = [b for b in "gri" if b in common]
    colours = [pair for pair in maps.COLOURS if pair[0] in common and pair[-1] in common]
    if len(optical) == 3:
        optical.insert(0, "rgb")
    if "ha" in common:
        optical.append("ha")
    other = [b for b in ("J", "H", "Ks", "xray", "hi") if b in common]
    rows = []
    for v in views:
        print(f"{v.angle:g} deg    " + " ".join(v.bands))
        totals = write_colours(v.folder, v.bands, v.prefix)
        rows.append({"inclination_deg": v.angle, **totals})
    if colours:
        with (data / f"{prefix}colours.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["inclination_deg", *colours],
                                    extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    png.mkdir(exist_ok=True)
    print(f"Writing PNGs to {png}")
    with rc_context(STYLE):
        fig = spectra.draw(views)
        if fig is not None:
            save(fig, png / f"{prefix}spectrum")
        if other:
            plate(views, other, png / f"{prefix}nir_xray_radio")
        if optical:
            plate(views, optical + colours, png / f"{prefix}optical")
