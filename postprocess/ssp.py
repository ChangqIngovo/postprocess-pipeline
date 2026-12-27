"""Build a local Padova 1994 / Chabrier SSP grid from the original BC03 release."""

import gzip
import hashlib
import tarfile
from pathlib import Path

import numpy as np

SHA256 = "d7b51afa4749591d23bb7af0cfb08acc042ed1523661581d0cffa01c603dcd7b"


def checksum(path):
    """Identify the exact archive or stellar library used for a run."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(stream):
    """Read one high-resolution GALAXEV ised_ASCII file from the 2003 archive."""
    with gzip.GzipFile(fileobj=stream) as f:
        header = [f.readline() for _ in range(42)]
        data = np.fromstring(f.read(), sep=" ")

    # The first 37 lines contain the count and 221 ages, starting at zero.
    years = np.fromstring(b"".join(header[:37]), sep=" ")[1:]
    age = years / 1e6  # yr to Myr, retaining the zero-age population.
    z = float(header[39].split(b"Z=")[1])  # Absolute metal mass fraction.

    # Each age has a length-prefixed spectrum and 52 auxiliary entries.
    n = int(data[0])
    wave = data[1 : n + 1]
    width = 1 + n + 1 + 52
    rows = data[n + 1 : n + 1 + len(years) * width].reshape(len(years), width)
    sed = rows[:, 1 : n + 1]  # Lsun/Å per formed Msun, Bruzual & Charlot (2003), arXiv:astro-ph/0309134.

    # Padova 1994 and Chabrier IMF, also used by Somerville et al. arXiv:2102.00108, p. 5.
    # Keep native samples and interpolate only the 25000 Å upper boundary.
    grid = np.append(wave[(wave >= 3400) & (wave < 25000)], 25000.0)
    spectra = np.array([np.interp(grid, wave, row) for row in sed], dtype=np.float32)
    return z, age, grid, spectra


def build(archive, output):
    """Verify the official tarball and save sed[metallicity, age, wavelength]."""
    if checksum(archive) != SHA256:
        raise ValueError("Expected the original BC03 Padova 1994 Chabrier archive (SHA256 mismatch)")

    models = {}
    with tarfile.open(archive, "r|gz") as files:
        for member in files:
            name = Path(member.name).name
            if name.startswith("bc2003_hr_") and name.endswith("_chab_ssp.ised_ASCII.gz"):
                z, age, wave, spectra = _read(files.extractfile(member))
                models[z] = spectra

    metals = sorted(models)
    sed = np.stack([models[z] for z in metals])
    np.savez_compressed(output, age=age, Z=metals, wave=wave, sed=sed, library="BC03 Padova94 Chabrier")


def prepare(output, archive=None):
    """Build the cache from a local archive or download the original once."""
    from tempfile import TemporaryDirectory
    from urllib.request import urlretrieve

    base = "https://www.bruzual.org/bc03/Original_version_2003/"
    filename = "bc03.models.padova_1994_chabrier_imf.tar.gz"
    output = Path(output)
    if output.suffix != ".npz" or output.exists():
        raise ValueError("choose a new .npz path for --ssp")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        if archive is None:
            archive = Path(tmp) / filename
            urlretrieve(base + filename, archive)
        grid = Path(tmp) / "bc03.npz"
        build(archive, grid)
        grid.rename(output)
