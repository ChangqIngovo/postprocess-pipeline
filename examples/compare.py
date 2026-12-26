"""Plot a sequence of centred demo views with a shared spatial scale per panel."""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
from matplotlib.figure import Figure


def read(path):
    """Read a map as flux per projected kpc² and locate its outer pixel edges."""
    image, h = fits.getdata(path, header=True)
    dx = h["CDELT1"]
    extent = []
    for i in (1, 2):
        low = h[f"CRVAL{i}"] - dx / 2  # lower face of the first pixel
        extent.extend([low, low + dx * h[f"NAXIS{i}"]])  # upper face of the last pixel
    return image / dx**2, extent  # correct for small differences in pixel scale


def compare(folder):
    """Show shared bands and peak-normalised H I spectra side by side."""
    paths = sorted(folder.glob("i*/hi.fits"), key=lambda p: fits.getval(p, "INCLIN"))
    if not paths:
        raise ValueError("Select an output folder with multiple H I views.")
    blue = LinearSegmentedColormap.from_list("blue", ["black", "#143365", "#3994c8", "#d1ffff", "white"])
    bands = {"hi": ("H I   21 cm", "inferno"), "ha": ("Hα", "magma"),
             "g": ("SDSS   g", blue), "Ks": ("2MASS   Ks", "afmhot")}
    names = [b for b in bands if all((p.parent / f"{b}.fits").exists() for p in paths)]
    fig = Figure(figsize=(3.3 * len(paths) + 1, 3.2 * len(names) + 2.7), facecolor="#0b111b")
    axes = fig.subplots(len(names) + 1, len(paths), squeeze=False,
                        gridspec_kw={"height_ratios": [1] * len(names) + [0.56]})
    fig.subplots_adjust(left=0.07, right=0.99, top=0.957, bottom=0.04, wspace=0.045, hspace=0.048)
    ink = "#e4edf5"
    for row, band in enumerate(names):
        maps = [read(p.parent / f"{band}.fits") for p in paths]
        peak = max(im.max() for im, _ in maps) or 1.0
        norm = AsinhNorm(peak / 300, vmin=0, vmax=peak)  # common stretch within a band
        name, cmap = bands[band]
        axes[row, 0].set_ylabel(name, color=ink, size=14, labelpad=12)
        for ax, (im, extent) in zip(axes[row], maps):
            ax.set_facecolor("black")
            ax.imshow(im, origin="lower", extent=extent, norm=norm, cmap=cmap)
            ax.set(xlim=(-18, 18), ylim=(-18, 18), xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if row == 0:
                ax.plot([-16, -11], [-15, -15], color="white", lw=2)
                ax.text(-13.5, -14, "5 kpc", color="white", ha="center", size=9)
    for col, path in enumerate(paths):
        angle = fits.getval(path, "INCLIN")
        label = {0: "Face-on   ·   ", 90: "Edge-on   ·   "}.get(angle, "")
        axes[0, col].set_title(f"{label}{angle:g}°", color=ink, weight="bold", fontsize=15, pad=11)
        spec = fits.getdata(path, "SPECTRUM")
        v, f = spec["VELOCITY"], spec["FLUX"]
        ax = axes[-1, col]
        ax.set_facecolor("#101f30")
        profile = f / (f.max() or 1)  # relative line shape, dimensionless
        ax.fill_between(v, profile, color="#53b9da", alpha=0.22)
        ax.plot(v, profile, lw=1.65, color="#9be4ff")
        ax.set(xlim=(-300, 300), ylim=(0, 1.16), xticks=[-200, 0, 200], yticks=[])
        ax.set_xlabel("Velocity  [km/s]", color=ink)
        ax.tick_params(colors=ink)
        ax.spines[:].set_visible(False)
    axes[-1, 0].set_ylabel("H I / peak", color=ink, size=13, labelpad=12)
    fig.savefig(folder / "inclinations.png", dpi=135)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    compare(parser.parse_args().folder)
