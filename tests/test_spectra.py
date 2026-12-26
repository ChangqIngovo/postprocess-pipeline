"""The standalone spectra retain calibrated FITS fluxes and passband gaps."""

import numpy as np
from astropy.io import fits

from postprocess import maps, spectra


def sample(folder, angle, bands):
    """Write small FITS spectra with overlapping optical and disjoint NIR passbands."""
    folder.mkdir()
    view = maps.View(folder, bands, angle, (-1, 1, -1, 1), 1)
    waves = {"g": [4000, 5000, 5500], "r": [5000, 5400, 6500],
             "H": [15000, 16000, 17000], "Ks": [20000, 21000, 22000]}
    for band in bands:
        if band in waves:
            x = np.array(waves[band])
            columns = {"WAVELENGTH": x, "FLUX": x * 1e-16, "RESPONSE": [0, 1, 0]}
        else:
            columns = {"VELOCITY": [-5, 0, 5], "FLUX": [0, 9 if angle else 1, 0]}
        cols = [fits.Column(name=name, format="D", array=a) for name, a in columns.items()]
        fits.BinTableHDU.from_columns(cols, name="SPECTRUM").writeto(view.path(band))
    return view


def test_spectra(tmp_path):
    """Use a common velocity span and draw each stellar wavelength only once."""
    view = sample(tmp_path / "edge", 90, ["hi", "ha", "g", "r", "H", "Ks"])
    fig = spectra.draw([view])
    hi, ha, optical, nir = fig.axes
    assert hi.get_xlim() == ha.get_xlim()
    np.testing.assert_array_equal(hi.lines[0].get_ydata(), [0, 9, 0])
    assert len(optical.lines) == 1
    wave = np.array([4000, 5000, 5400, 5500, 6500])
    np.testing.assert_array_equal(optical.lines[0].get_xdata(), wave / 1e4)
    np.testing.assert_array_equal(optical.lines[0].get_ydata(), wave * 1e-16)
    assert len(nir.lines) == 2
    assert nir.lines[0].get_xdata()[-1] < nir.lines[1].get_xdata()[0]


def test_partial_views(tmp_path):
    """Keep only shared spectra, with one legend entry per inclination."""
    face = sample(tmp_path / "face", 0, ["hi", "g", "H"])
    edge = sample(tmp_path / "edge", 90, ["hi", "g"])
    fig = spectra.draw([face, edge])
    line, optical = fig.axes
    assert line.get_yscale() == "log"
    assert [curve.get_ydata().max() for curve in line.lines] == [1, 9]
    assert len(optical.lines) == len(fig.legends[0].get_texts()) == 2
    edge.bands = ["xray"]
    assert spectra.draw([edge]) is None
