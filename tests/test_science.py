"""Conservation and display conventions for the scientific figures."""

import numpy as np
import pytest
from astropy.io import fits
from matplotlib import rc_context

from examples import science
from postprocess import maps, plots


@pytest.mark.parametrize("band", ["hi", "ha"])
def test_pv(band):
    """Integrating the PV diagram over X recovers the absolute aperture spectrum."""
    path = science.SAMPLE / "data" / f"i90_{band}_cube.fits"
    pv, (v0, v1, x0, x1) = science.pv(path)
    table = fits.getdata(path, "SPECTRUM")
    dx = (x1 - x0) / pv.shape[0]
    flux = table["FLUX"]
    # Use the cube writer's absolute tolerance in the faint float32 wings.
    np.testing.assert_allclose(pv.sum(axis=0) * dx, flux, rtol=2e-6, atol=flux.max() * 1e-11)
    dv = (v1 - v0) / pv.shape[1]
    centres = v0 + (np.arange(pv.shape[1]) + 0.5) * dv
    np.testing.assert_allclose(centres, table["VELOCITY"])


def test_channels():
    """Use the same colour limits and the same H I velocity cuts within each row."""
    edge = maps.read(science.SAMPLE / "data", "i90_")
    with rc_context(plots.STYLE):
        fig = science.channels(edge)
    axes = [ax for ax in fig.axes if ax.images]
    assert len(axes) == 6
    for row, palette in ((axes[:3], "inferno"), (axes[3:], "magma")):
        assert len({ax.images[0].get_clim() for ax in row}) == 1
        assert all(ax.images[0].cmap.name == palette for ax in row)
    assert [ax.get_title() for ax in axes[:3]] == [ax.get_title() for ax in axes[3:]]
