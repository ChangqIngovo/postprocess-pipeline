"""Stellar population weights and the Hα velocity-to-wavelength conversion."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy import units as u
from astropy.constants import c
from astropy.io import fits
from matplotlib.figure import Figure

from examples.amrex import stellar_plot
from postprocess import plots, quokka, spectra


def weights(ax, stars):
    """Show the initial mass assigned to each emitting particle at its current position."""
    x = stars["star_x"] * 1000  # kpc to pc
    mass = stars["birth_mass"]
    single = stars.get("is_single", np.zeros(len(x), dtype=bool))
    for i, (mask, label) in enumerate(((~single, "Composite"), (single, "Single star"))):
        if mask.any():
            bars = ax.bar(x[mask], mass[mask], width=0.1, color=plots.PALETTE[i], label=label)
            ax.bar_label(bars, fmt="%g", padding=2, fontsize=9)
    ax.set(xlim=(0, 1.8), xticks=np.arange(0.2, 1.8, 0.2), ylabel=r"Birth mass weight [$M_\odot$]")
    ax.margins(y=0.22)


def wavelength(ax, ha_cube):
    """Use the relativistic VELO convention for both rest wavelengths."""
    with fits.open(ha_cube) as hdus:
        rest = hdus[0].header["RESTWAV"] * 1e10  # m to Å
        v = hdus["SPECTRUM"].data["VELOCITY"]  # km/s
    speed = c.to_value(u.km / u.s)
    doppler = np.sqrt((speed + v) / (speed - v))
    old = c.to_value(u.AA / u.s) / 457e12
    for i, (wave, label, style) in enumerate(((rest, "FITS", "-"), (old, "457 THz", "--"))):
        colour = plots.PALETTE[i]
        ax.plot(v, wave * doppler, style, color=colour, label=f"{label}   ({wave:.3f} Å)")
        ax.plot(0, wave, "o", color=colour, ms=4)
    bias = speed * (old**2 - rest**2) / (old**2 + rest**2)
    ax.axvline(0, color="0.65", ls=":", lw=0.8, zorder=0)
    ax.text(0.96, 0.06, rf"$\Delta v_0 = {bias:.2f}$ km s$^{{-1}}$", ha="right", transform=ax.transAxes)
    ax.set(xlabel=r"$v_{\rm los}$ [km s$^{-1}$]", ylabel=r"Vacuum wavelength [Å]")
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.legend(loc="upper left")


def figure(ha_cube: Path):
    """Compare the same two synthetic birth events and calibrate a saved Hα cube."""
    fig = Figure(figsize=(10, 4.8))
    grid = fig.add_gridspec(2, 2, wspace=0.27, hspace=0.34, left=0.07, right=0.98, bottom=0.12, top=0.91)
    upper = fig.add_subplot(grid[0, 0])
    lower = fig.add_subplot(grid[1, 0], sharex=upper, sharey=upper)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        stellar_plot(path)
        for ax, letter, mode in ((upper, "a", "ensemble"), (lower, "b", "resolved")):
            spectra.panel(ax, letter, f"Mock stellar populations, {mode}")
            weights(ax, quokka.load(path, "disk", mode))
    upper.tick_params(labelbottom=False)
    lower.set_xlabel(r"Particle position $X$ [pc]")
    lower.legend(loc="upper right")
    ax = fig.add_subplot(grid[:, 1])
    spectra.panel(ax, "c", r"H$\alpha$ rest wavelength")
    wavelength(ax, ha_cube)
    return fig
