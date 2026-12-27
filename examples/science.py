"""Plot the Milky Way example and the P0 experiments from the repository root."""

import argparse
import os
import sys
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits
from matplotlib import rc_context
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from examples import calibration
from postprocess import maps, plots, spectra
from postprocess.__main__ import main

SAMPLE = Path(__file__).parent
UNITS = {"hi": "Jy", "ha": r"erg s$^{-1}$ cm$^{-2}$ (km s$^{-1}$)$^{-1}$"}


def pv(path):
    """Sum over projected height and retain flux density per kpc along X."""
    with fits.open(path) as hdus:
        h = hdus[0].header
        density = hdus[0].data.sum(axis=1, dtype=float) / abs(h["CDELT1"])
        extent = []
        for j in (3, 1):  # FITS velocity and X axes, measured at pixel edges
            start = h[f"CRVAL{j}"] + (0.5 - h[f"CRPIX{j}"]) * h[f"CDELT{j}"]
            extent.extend([start, start + h[f"NAXIS{j}"] * h[f"CDELT{j}"]])
    return density.T, extent


def kinematics(views, edge):
    """Align the edge-on PV diagrams with the absolute aperture spectra."""
    fig = Figure(figsize=(10.2, 7.4))
    axes = []
    for j, band in enumerate(UNITS):
        x = 0.85 + j * 5.05
        values, extent = pv(edge.path(band + "_cube"))
        cmap, norm = maps.line_scale(band, [values])
        ax = plots.axes(fig, x, 4.44, 4.08, 1.97)
        ax.set_facecolor("black")
        im = ax.imshow(values, extent=extent, origin="lower", aspect="auto",
                       cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(rf"({'ab'[j]})   {maps.LABELS[band]}    $i=90^\circ$", loc="left", fontsize=12)
        ax.set(xlabel=r"$v_{\rm los}$ [km s$^{-1}$]", ylabel=r"$X$ [kpc]")
        ax.tick_params(top=True, right=True, color="white")
        axes.append(ax)
        cax = plots.axes(fig, x, 3.66, 4.08, 0.09)
        bar = fig.colorbar(im, cax=cax, orientation="horizontal")
        bar.set_label(UNITS[band] + r" kpc$^{-1}$", size=10, labelpad=1)
        ax = plots.axes(fig, x, 0.52, 4.08, 2.15)
        spectra.panel(ax, "cd"[j], maps.LABELS[band])
        spectra.line(ax, views, band)
        axes.append(ax)
    span = max(abs(v) for ax in axes for v in ax.get_xlim())
    for ax in axes:
        ax.set_xlim(-span, span)
    legend = [Line2D([], [], label=rf"$i={v.angle:g}^\circ$", **spectra.style(j))
              for j, v in enumerate(views)]
    fig.legend(handles=legend, loc="upper center", ncols=len(views), fontsize=11,
               title=maps.caption(views), title_fontsize=15)
    return fig


def channels(view):
    """Compare the two lines near the H I horns and the systemic velocity."""
    table = fits.getdata(view.path("hi"), "SPECTRUM")
    v, flux = table["VELOCITY"], table["FLUX"]
    blue = v[v < 0][flux[v < 0].argmax()]
    red = v[v > 0][flux[v > 0].argmax()]
    fig = Figure(figsize=(10.6, 5.88))
    fig.suptitle(rf"{maps.caption([view])}    $i={view.angle:g}^\circ$    "
                 rf"$\Delta v={fits.getval(view.path('hi'), 'DV'):g}$ km s$^{{-1}}$", fontsize=14)
    x0, x1, y0, y1 = maps.bounds([view])
    half = 0.25 * (x1 - x0)  # a 2:1 frame leaves room for labels above a thin disc
    mid = (y0 + y1) / 2
    for j, band in enumerate(UNITS):
        with fits.open(view.path(band + "_cube")) as hdus:
            velocity = hdus["SPECTRUM"].data["VELOCITY"]
            index = [np.argmin(abs(velocity - u)) for u in (blue, 0, red)]
            images = hdus[0].data[index].astype(float) / view.area  # per square arcsecond
        cmap, norm = maps.line_scale(band, images)
        y = 3.55 - 2.55 * j
        for k, image in enumerate(images):
            ax = plots.axes(fig, 0.58 + 3.38*k, y, 3.26, 1.63)
            im = maps.draw(ax, view, band, image, (x0, x1, mid-half, mid+half),
                           cmap, norm, "abcdef"[3*j+k])
            ax.set_title(rf"$v_{{\rm los}}={velocity[index[k]]:+g}$ km s$^{{-1}}$", fontsize=11)
            ax.tick_params(labelleft=k == 0, labelbottom=j == 1)
            if not k:
                ax.set_ylabel(r"$h$ [kpc]")
            if j:
                ax.set_xlabel(r"$X$ [kpc]", labelpad=1)
        cax = plots.axes(fig, 1.7, y - (0.56 if j else 0.16), 7.8, 0.075)
        bar = fig.colorbar(im, cax=cax, orientation="horizontal")
        bar.set_label(UNITS[band] + r" arcsec$^{-2}$", size=9, labelpad=1)
    return fig


def patch(folder, ncores):
    """Observe one 0.96 pc patch twice, with zero background in the transfer run."""
    source = folder / "patch.npz"
    if main(["demo", str(source), "--model", "patch", "--seed", "42"]):
        raise ValueError("could not generate the disc patch")
    for model in ("thin", "transfer"):
        args = ["observe", str(source), "--bands", "hi", "--hi-model", model, "-i", "0", "90",
                "--pixel-pc", "0.96", "--dv", "2", "--ncores", str(ncores), "--out", str(folder / model)]
        if model == "transfer":
            args += ["--hi-background", "0"]
        if main(args):
            raise ValueError(f"could not observe the {model} patch")


def absorption(folder):
    """Compare H I spectra and fractional loss on matched lines of sight."""
    fig = Figure(figsize=(10.1, 7.4))
    norm = Normalize(0, 0)
    for j, angle in enumerate((0, 90)):
        pair = [maps.read(folder / m / f"i{angle}") for m in ("thin", "transfer")]
        thin, transfer = [v.surface("hi") for v in pair]
        ratio = np.full_like(thin, np.nan)
        np.divide(transfer, thin, out=ratio, where=thin > 0)
        loss = 100 * (1 - ratio)  # percentage of the optically thin line integral
        norm.vmax = max(norm.vmax, np.nanmax(loss))  # one linear scale for both projections
        total = 100 * (1 - transfer.sum() / thin.sum())  # flux-weighted loss
        print(f"{angle:g} deg    H I flux loss {total:.2f}%")
        ax = plots.axes(fig, 0.7 + 2.9*j, 4.44 - 2.12*j, 2.12, 2.12 * (j+1))
        im = maps.draw(ax, pair[0], "hi", loss, pair[0].extent, "inferno", norm, "ab"[j])
        ax.set_title(rf"$i={angle}^\circ$", fontsize=12)
        ax.set(xlabel=r"$X$ [kpc]", ylabel=r"$h$ [kpc]")
        ax = plots.axes(fig, 6.58, 4.25 - 3.15*j, 3.38, 2.29)
        spectra.panel(ax, "cd"[j], rf"$i={angle}^\circ$    Integrated loss {total:.2f}%")
        spectra.line(ax, pair, "hi")
    handles = [Line2D([], [], label=name, **spectra.style(k))
               for k, name in enumerate(("Optically thin", "Transfer"))]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.17, 0.41), fontsize=11)
    cax = plots.axes(fig, 0.7, 1.49, 5.02, 0.1)
    bar = fig.colorbar(im, cax=cax, orientation="horizontal")
    bar.set_label(r"$100\,(1-I_{\rm transfer}/I_{\rm thin})$ [%]")
    fig.suptitle(r"Synthetic disc patch    $\Delta x=0.96$ pc    $T_{\rm s}=T_{\rm kin}$    $T_{\rm bg}=0$ K",
                 fontsize=14)
    return fig


def publish(source, target):
    """Keep outputs from concurrent jobs with the same tag intact."""
    with source.open("rb") as src, target.open("xb") as dst:
        copyfileobj(src, dst)


def run():
    """Use separate job tags for figures and the four patch FITS products."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SAMPLE, help="output root for data/ and png/")
    parser.add_argument("--tag", default="science")
    parser.add_argument("--ncores", type=int, default=os.environ.get("PBS_NCPUS", "1"))
    args = parser.parse_args()
    if not args.tag.replace("-", "").isalnum():
        parser.error("use letters, digits or hyphens for the run tag")
    data, png = args.root / "data", args.root / "png"
    prefix = args.tag + "_"
    for path in (data, png):
        path.mkdir(parents=True, exist_ok=True)
        if any(path.glob(prefix + "*")):
            parser.error(f"outputs for {args.tag} already exist. Choose another --tag")
    views, _, _ = plots.products(SAMPLE)
    views.sort(key=lambda v: v.angle)
    edge = next(v for v in views if v.angle == 90)
    with TemporaryDirectory(dir=data) as tmp, rc_context(plots.STYLE):
        folder = Path(tmp)
        plots.plate(views, ["rgb", "hi", "ha"], folder / "galaxy")
        plots.save(kinematics(views, edge), folder / "kinematics")
        plots.save(channels(edge), folder / "channels")
        plots.save(calibration.figure(edge.path("ha_cube")), folder / "calibration")
        patch(folder, args.ncores)
        plots.save(absorption(folder), folder / "absorption")
        for path in folder.glob("*/i*/hi.fits"):
            name = f"{prefix}{path.parent.parent.name}_{path.parent.name}_hi.fits"
            publish(path, data / name)
        for path in folder.glob("*.png"):
            publish(path, png / (prefix + path.name))
    print(f"Plots  {png}/{prefix}*.png")


if __name__ == "__main__":
    try:
        run()
    except (OSError, ValueError) as exc:
        sys.exit(f"WARNING: {exc}")
