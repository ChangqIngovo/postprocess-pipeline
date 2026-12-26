"""Full-aperture spectra at each inclination, read directly from FITS tables."""

import numpy as np
from astropy.io import fits
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

from .maps import LABELS, caption

LINES = {"hi": r"$S_\nu$ [Jy]", "ha": r"$F_v$ [erg s$^{-1}$ cm$^{-2}$ (km s$^{-1}$)$^{-1}$]"}
WINDOWS = {"SDSS": ("g", "r", "i"), "2MASS": ("J", "H", "Ks")}


def style(index):
    """Use the same colour for an inclination throughout the figure."""
    from .plots import PALETTE

    cycle, colour = divmod(index, len(PALETTE))
    return {"color": PALETTE[colour], "ls": ("-", "--", ":", "-.")[cycle % 4]}


def panel(ax, letter, title):
    """Label a panel and show a faint reference grid behind the data."""
    ax.set_title(f"({letter})   {title}", loc="left", fontsize=12, pad=7, y=1)
    ax.yaxis.set_offset_position("right")
    ax.tick_params(which="both", top=True, right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9", lw=0.5)


def line(ax, views, band):
    """Keep absolute line strengths visible even when a narrow face-on peak dominates."""
    peaks = []
    low = 0.0
    for k, view in enumerate(views):
        table = fits.getdata(view.path(band), "SPECTRUM")
        ax.step(table["VELOCITY"], table["FLUX"], where="mid", lw=1.2, **style(k))
        peaks.append(table["FLUX"].max())
        low = min(low, table["FLUX"].min())
    ax.set_xlabel(r"$v_{\rm los}$ [km s$^{-1}$]")
    ax.set_ylabel(LINES[band], fontsize=10)
    if low == 0 and min(peaks) > 0 and max(peaks) > 6 * min(peaks):
        ax.set_yscale("log")
        ax.set_ylim(min(peaks) / 20, max(peaks) * 1.5)  # show each peak and its shoulders
    else:
        ax.ticklabel_format(axis="y", scilimits=(-2, 3), useMathText=True)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        high = max(0., max(peaks))
        ax.set_ylim(1.1 * low, 1.1 * high if high or low else 1)


def segments(tables):
    """Merge duplicate samples from overlapping filters and leave real spectral gaps open."""
    wave, flux = np.array([]), np.array([])
    for table in tables:
        x = table["WAVELENGTH"] / 1e4  # Å to µm
        if wave.size and x[0] > wave[-1]:
            yield wave, flux
            wave, flux = np.array([]), np.array([])
        wave, first = np.unique(np.concatenate((wave, x)), return_index=True)
        flux = np.concatenate((flux, table["FLUX"]))[first]  # take one Fλ per wavelength
    yield wave, flux


def continuum(ax, views, bands):
    """Plot stellar Fλ over the sampled wavelengths and show relative filter throughput above."""
    for k, view in enumerate(views):
        tables = [fits.getdata(view.path(b), "SPECTRUM") for b in bands]
        for wave, flux in segments(tables):
            ax.plot(wave, flux, lw=0.8, **style(k))
    for band, table in zip(bands, tables):
        wave = table["WAVELENGTH"] / 1e4  # Å to µm
        response = table["RESPONSE"]
        curve = response / (response.max() or 1)  # relative throughput per filter
        ax.fill_between(wave, 1, 1 - 0.12 * curve, transform=ax.get_xaxis_transform(),
                        color="#dde5ee", lw=0)
        label = r"$K_{\rm s}$" if band == "Ks" else f"${band}$"
        ax.text(np.mean(wave[[0, -1]]), 0.945, label, transform=ax.get_xaxis_transform(),
                ha="center", va="center", fontsize=11)
    ax.set_xlabel(r"Wavelength [$\mu$m]")
    ax.set_ylabel(r"$F_\lambda$ [erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$]", fontsize=10)
    ax.ticklabel_format(axis="y", scilimits=(-2, 3), useMathText=True)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.margins(x=0.01)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.16)  # clear the filter strip


def draw(views):
    """Return one figure for the shared spectra, or None for image-only inputs."""
    bands = set.intersection(*(set(v.bands) for v in views))
    lines = [b for b in LINES if b in bands]
    windows = {name: [b for b in group if b in bands] for name, group in WINDOWS.items()
               if bands.intersection(group)}
    rows = bool(lines) + len(windows)
    if not rows:
        return None

    legend_space = 0.82 + 0.25 * ((len(views) - 1) // 6)  # inches, six labels per row
    title = caption(views)
    if title:
        legend_space += 0.34  # room for the target above the inclination legend
    fig = Figure(figsize=(10, 3.0 * rows + legend_space - 0.28))
    layout = fig.add_gridspec(rows, 2, hspace=0.51, wspace=0.26, left=0.09, right=0.985,
                              top=1 - legend_space / fig.get_figheight(), bottom=0.5 / fig.get_figheight())
    tags = iter("abcd")
    profiles = []
    for j, band in enumerate(lines):
        ax = fig.add_subplot(layout[0, j] if len(lines) > 1 else layout[0, :])
        panel(ax, next(tags), LABELS[band])
        line(ax, views, band)
        profiles.append(ax)
    if profiles:
        span = max(max(np.abs(ax.get_xlim())) for ax in profiles)
        for ax in profiles:
            ax.set_xlim(-span, span)  # compare velocities on the same scale
    for row, (name, group) in enumerate(windows.items(), start=int(bool(lines))):
        ax = fig.add_subplot(layout[row, :])
        panel(ax, next(tags), f"{name} stellar continuum")
        continuum(ax, views, group)
    legend = [Line2D([], [], **style(k), label=rf"$i={v.angle:g}^\circ$") for k, v in enumerate(views)]
    fig.legend(handles=legend, loc="upper center", ncols=min(len(legend), 6), fontsize=11,
               title=title or None, title_fontsize=15)
    return fig
