# postprocess-pipeline

How does the same rotating disc appear in H I, Hα and starlight?
This Python pipeline projects gas cells and stellar populations along the same
line of sight at each requested inclination. Each band yields a FITS image
and an integrated spectrum. Add `--cube` to keep **a spectrum at every pixel**.

[1 pc example (PDF)](examples/qed1pc.pdf) ·
[Velocity maps and pixel spectra (PDF)](examples/cubes/moments.pdf) ·
[Input files](examples/qed1pc) ·
[Whole spiral (PDF)](examples/inclinations.pdf) ·
[Physical model](MODEL.md)

## Start with the 1 pc sample

On Gadi, use the [PBS instructions](#run-on-gadi). For a local run, the
default example is a synthetic patch of the disc midplane. We match the
**0.96 pc** cell width reported for the nominal 1 pc run of
[He et al., QED VI, §2](https://arxiv.org/abs/2610.35115).

| Quantity | Test patch | QED VI 1 pc run |
|---|---:|---:|
| Grid | 96 × 96 × 192 | 1024 × 1024 × 8192 |
| Gas cells | 1,769,472 | 8,589,934,592 |
| Extent | 92.16 × 92.16 × 184.32 pc | ≈0.98 × 0.98 × 7.84 kpc |

The density, velocity, ionisation and 4,608 stellar populations are generated
analytically. This test exercises the observing pipeline on a small uniform
grid. The full simulation needs a separate memory and I/O estimate.
Pass the **directory** `examples/qed1pc` as one snapshot. It contains four
numbered NPZ parts. The reader checks completeness and assembles the gas
and stellar arrays in order before calculating any line of sight.

~~~bash
git clone https://github.com/ChangqIngovo/postprocess-pipeline.git
cd postprocess-pipeline
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade 'pip>=23'
python -m pip install -e '.[quokka,test]'
python -m postprocess check examples/qed1pc --dust
python -m postprocess observe examples/qed1pc --bands hi ha --pixel-pc 0.96 --out out-lines
~~~

Use Python 3.10 or newer. For NPZ files alone, `python -m pip install -e .`
is sufficient. The gas lines work offline. For stellar light, prepare the
[original BC03 Padova 1994 Chabrier archive](https://www.bruzual.org/bc03/Original_version_2003/bc03.models.padova_1994_chabrier_imf.tar.gz)
once. The command downloads 71.5 MB, verifies SHA-256 and builds `.cache/bc03.npz`.
It also accepts `--archive /path/to/local.tar.gz`. Run from the repository root
or specify `--ssp /path/to/bc03.npz` for a shared cache.

~~~bash
python -m postprocess prepare
python -m postprocess observe examples/qed1pc --bands all --dust --pixel-pc 0.96 --beam 0.05 --sigma 5 --ncores 4 --out out-patch
python -m pytest -q
~~~

The example uses a common Gaussian beam of 0.05 arcsec, or 2.42 pc FWHM
at 10 Mpc. This is a test PSF. Use `--beam 0` for an unsmoothed projection.
The gas grid spacing, map pixel width and PSF FWHM are independent. Gas FITS
headers give `DXMINPC` and `DXMAXPC`, and all maps give `PIXPC` and `PSFPC`.

![Multi-band images and spectra for the synthetic 1 pc patch](examples/qed1pc.png)

To regenerate the input in a single file or in four parts, choose a new path.
The default seed is 42. The third example uses exactly 1.00 pc cells at the
same grid dimensions, so the physical extent also changes.

```bash
python -m postprocess demo patch.npz
python -m postprocess demo split-patch --parts 4
python -m postprocess demo exact.npz --cell-pc 1
```

## Spectral cubes

Use `--bands` for the observations and `--cube` for the bands that need
spatially resolved spectra. With no names after `--cube`, every selected
band gets a cube. Omit the flag for the original images and integrated
spectra alone. The first command reproduces the gas example without BC03.
The second needs the stellar templates and saves cubes only for H I, Hα and g.

~~~bash
python -m postprocess observe examples/qed1pc --bands hi ha --cube \
    --pixel-pc 0.96 --beam 0.05 --sigma 5 --dust --out out-lines-3d
python -m postprocess observe examples/qed1pc --bands all --cube hi ha g \
    --pixel-pc 0.96 --beam 0.05 --sigma 5 --dust -i 0 45 75 90 --out out-mixed
~~~

Each `<band>_cube.fits` holds a float32 primary array indexed in Python
as `[channel, sky height, x]`. Spatial coordinates are projected kpc.
`SPECTRUM` contains the channel coordinates and the full-aperture flux
density. Summing the cube over both spatial axes reproduces its `FLUX` column.

| Cube | Spectral coordinate | Value per spatial pixel |
|---|---|---|
| [hi_cube.fits](examples/cubes/hi_cube.fits) | `VELOCITY` in km/s | Jy |
| [ha_cube.fits](examples/cubes/ha_cube.fits) | `VELOCITY` in km/s | erg/s/cm² per km/s |
| `g`, `r`, `i`, `J`, `H`, `Ks` | `WAVELENGTH` in Å | Stellar flux density in erg/s/cm²/Å before filter weighting |

Each line file also contains `MOMENT0` (integrated line flux per pixel),
`MOMENT1` (mean receding velocity) and `MOMENT2` (observed velocity
dispersion). The last two are in km/s and are NaN where the line flux is
zero. The figure marks two sightlines on each map and plots their spectra.

![H I and Hα velocity moments and individual pixel spectra at 90 degrees](examples/cubes/moments.png)

Extract the spectrum of the brightest H I pixel and a 5 × 5 aperture in the
included edge-on example. This cube has 44 channels of width 5 km/s and
204 × 108 spatial pixels of width 0.96 pc.

~~~python
import numpy as np
from astropy.io import fits

with fits.open("examples/cubes/hi_cube.fits", memmap=True) as f:
    cube = f[0].data
    v = f["SPECTRUM"].data["VELOCITY"].copy()  # km/s
    y, x = np.unravel_index(f["MOMENT0"].data.argmax(), cube.shape[1:])
    pixel = cube[:, y, x].copy()  # Jy
    aperture = cube[:, y-2:y+3, x-2:x+3].sum(axis=(1, 2), dtype=float)  # Jy
    channel = cube[np.argmin(abs(v - 7.5))].copy()  # map at +7.5 km/s
    print(y, x, pixel.sum(dtype=float) * f[0].header["DV"])  # Jy km/s
~~~

For starlight, each band retains the BC03 samples and filter knots across
its own wavelength range. Read `SPECTRUM.WAVELENGTH` directly or pass
`fobj=f` to `astropy.wcs.WCS(f[0].header, fobj=f)` for the irregular
`WAVE-TAB` axis. The filter transmission is in `SPECTRUM.RESPONSE`.
Stellar velocities and nebular lines are excluded from these continua.
Use the separate Hα cube for ionised gas kinematics.

The pipeline writes spectral blocks in order. Allow about
`4 × channels × height × width` bytes per cube plus FITS extensions.
`summary.json` records each file's shape, units and size. Run `observe`
on the snapshot to add cubes to a new output folder. The `plot` command
can redraw velocity maps from saved cubes but cannot infer a local spectrum
from a previously integrated observation.

## Parallel execution

Use `--ncores N` on `observe` for **1 to 32** CPU workers on one node.
The command defaults to one worker. Each run reads the input and BC03
library once. Up to four views run concurrently and divide the budget
equally. With 32 workers, one view can use up to 32 workers and four views
use up to eight each. The pipeline processes additional angles as views
finish. Choose no more cores than your allocation.

The workers share input arrays. They process batches of gas cells, line
profiles, foreground columns and stellar spectra using NumPy and SciPy.
The main thread of each view adds each batch in input order to keep
floating-point reductions reproducible. Axial dust columns use cumulative
sums. Figure rendering runs serially after the FITS files are complete.
The per-view `summary.json` records `ncores` and `workers`. For a large input,
submit fewer simultaneous angles to limit the number of projected arrays
in memory. A 32-worker allocation does not imply a 32-fold speedup.

## Whole-disc comparison

The original [synthetic spiral](examples/disc.npz) is still available for
galaxy-scale tests. Its 175,616 cells have a width of 300 pc and it contains
21,000 stellar populations. Its H I mass of 5 billion solar masses gives
212.224 Jy km/s at 10 Mpc. To generate another realisation use
`python -m postprocess demo disc43.npz --model disc --seed 43`.

[Optical maps (PDF)](examples/optical.pdf) ·
[Integrated colours (CSV)](examples/colours.csv) ·
[FITS and spectra](examples/observation)

## Choose the inclination

Set `--inclination` (or `-i`) to one or more angles in degrees. The angle
is measured from the disc normal. Use 0 for face-on, 90 for edge-on
(the default), or any intermediate value, including fractional degrees.

```bash
python -m postprocess check examples/disc.npz -i 0 45 75 90 --dust
python -m postprocess observe examples/disc.npz --bands hi ha -i 37.5 --out out-tilted
python -m postprocess observe examples/disc.npz --bands all --inclination 0 45 75 90 --dust --beam 8 --sigma 5 --out out-views
```

A single angle writes directly to the requested folder. Multiple angles
produce `i0/`, `i45/`, `i75/` and `i90/` in this example. Each folder contains
its own maps, spectra, summary and preview. The parent folder contains the
comparison figures in PDF and PNG. A run with only optical bands also works.

![The sample at four inclinations](examples/inclinations.png)

All columns share the same physical field of view. Each row has one colour
scale. The line profiles in this comparison are normalised to their own peaks. The FITS spectra
retain their physical units. At 0°, 45°, 75° and 90°, the H I flux-weighted
velocity dispersions are 11.5, 105.2, 143.3 and 148.4 km/s, respectively.
The integrated H I flux is 212.224 Jy km/s in every view.

## Optical light and colours

Use `--bands visible` for the SDSS g, r and i bands alone, or `--bands all`
to include the lines and near-infrared bands. The optical images trace
stellar light. Hα emission is a separate measurement.

![Optical continuum, surface brightness and AB colour maps](examples/optical.png)

Rows show the SDSS colour composite, the g, r and i surface brightnesses,
then g−r and r−i in AB magnitudes. Annotations marked *total* refer to
the full aperture. For this dust-attenuated test disc the integrated g−r
changes from 0.493 mag face-on to 0.687 mag edge-on. This depends on the
assumed stellar populations and dust distribution.

### Replot existing observations

The `plot` command reads an observation folder or a parent folder containing
inclinations. It needs no input snapshot, template cache or H I file.

```bash
python -m postprocess plot out-views
python -m postprocess plot out-views/i45
```

The command regenerates the figures and derived colours in that folder.
It preserves the original band FITS files. It can use only the filters
previously observed. If the original run lacks g, r or i, generate a new
observation with the missing bands.

| Product | Contents |
|---|---|
| `preview.png`, `preview.pdf` | All measured maps and full-aperture spectra for one inclination, with physical units |
| `moments.png`, `moments.pdf` | Surface brightness, velocity, dispersion and pixel spectra for available gas cubes |
| `inclinations.png`, `inclinations.pdf` | Shared bands for multiple views, with overlaid gas profiles when present |
| `optical.png`, `optical.pdf` | Available optical maps, three-band RGB if possible, and the available colours |
| `g-r.fits`, `r-i.fits` | Per-view colour images with `BUNIT=mag`, `MAGSYS=AB` and the integrated colour in `COLINT` when defined |
| `colours.csv` | Integrated colours in AB mag by inclination in degrees, when a pair of filters is available |

The top-level comparison uses the bands shared by every view. For a multi-angle
run, each subdirectory retains all of its individual band images and spectra.

## Choose a measurement

| Selection after `--bands` | Map per pixel | Full-aperture spectrum |
|---|---|---|
| `hi` | Velocity-integrated H I 21 cm flux, Jy km/s | Flux density in Jy against velocity in km/s |
| `ha` | Hα line flux, erg/s/cm² | Flux per km/s against velocity in km/s |
| `visible` | SDSS `g r i` flux densities, Jy | Stellar continuum in erg/s/cm²/Å against wavelength in Å |
| `nir` | 2MASS `J H Ks` flux densities, Jy | Stellar continuum in the same units |

- Combine groups or individual filters, e.g. `--bands hi ha g Ks`. Names are case-sensitive.
- `all` requires every band. `auto` explicitly selects the bands supported at every requested angle.
  If this includes starlight the SSP cache is still required.
- `check` lists available fields and explains each exclusion. Run it with the same
  `--inclination`, `--dust`, `--profile` and `--stellar-z` options as the observation.
- An invalid selection, missing mandatory array, incompatible shape, invalid value or
  existing output directory produces `WARNING` on stderr and exit status 2.
  A mixed request fails together. The final directory appears only after all products succeed.

For instance, a file containing only gas density and temperature lacks the
information to separate H I, H II and molecular hydrogen. The pipeline does
not infer neutral hydrogen from the total gas density.

## Input fields

Each NPZ field is a finite, real, one-dimensional array in the units below.
Use one row per **leaf** cell and one row per star particle. These two counts
can differ. The NPZ format assumes these units and cannot detect a silent
unit mismatch. Both coordinates and velocities must be in the galaxy frame.

| Required for | Field names | Units or convention |
|---|---|---|
| Both lines | `gas_x size temp` | x in kpc, cell side in pc, temperature in K |
| H I | `nhi` | Neutral atomic hydrogen per cm³ |
| Hα | `nhii ne` | Protons and electrons per cm³ |
| Starlight | `star_x birth_mass age star_Z` | x in kpc, initial mass in solar masses, age in Myr, absolute metal mass fraction |

Add the components below for the requested angle. Positions are in kpc and
velocities are in km/s. The x axis is the line of nodes.

| Inclination | Gas lines | Starlight |
|---|---|---|
| 0° | `gas_y vz` | `star_y` |
| Between 0° and 90° | `gas_y gas_z vy vz` | `star_y star_z` |
| 90° | `gas_z vy` | `star_z` |

With `--dust`, each sample integrates `av_per_pc` (mag/pc) along the
chosen direction. This requires a complete uniform cubic mesh with all three
gas coordinates, `size` and, for starlight, all three stellar coordinates.
Alternatively, supply a foreground screen in magnitudes (`gas_av` for Hα,
`star_av` for stars) and set the scalar `av_inclination` in degrees. For old
files without this tag, the screen applies only at 90°. A mismatched screen
is rejected. Where both inputs exist, the volume opacity takes precedence.
The H I calculation is independent of dust. Regenerate older synthetic files
with `demo --model disc` for new views.

Use `--stellar-z 0.02` only to assume a single stellar
metal mass fraction when `star_Z` is missing. It will not override measured values.

## Read QUOKKA output

Run `check` before processing a plotfile. The two profiles follow
[QUOKKA at ee7e2ed](https://github.com/quokka-astro/quokka/tree/ee7e2ed807e8f7ff9354918d82c668881687a2c3).
They require a three-dimensional Cartesian AMReX plotfile in CGS with
`metadata.yaml`. The reader retains the plotfile coordinates. The disc must
already lie in the x–y plane. The observer is on the negative y axis at 90° and the negative z axis at 0°.

~~~bash
python -m postprocess check /path/to/plt00010 --profile dtype3d
python -m postprocess observe /path/to/plt00010 --profile dtype3d --bands hi ha --cube --out out-front
python -m postprocess check /path/to/plt00100 --profile disk --stellar-z 0.02
python -m postprocess observe /path/to/plt00100 --profile disk --stellar-z 0.02 --bands g Ks --cube --out out-stars
~~~

| Profile | Scope |
|---|---|
| [`dtype3d`](https://github.com/quokka-astro/quokka/blob/ee7e2ed807e8f7ff9354918d82c668881687a2c3/src/problems/DTypeFront3D/testDTypeFront3D.cpp) | DTypeFront3D ionisation-front test. The user asserts the handwritten H/H⁺/e⁻ network. The reader checks the EOS, radiation groups, species densities and cell geometry before deriving gas properties. |
| [`disk`](https://github.com/quokka-astro/quokka/blob/ee7e2ed807e8f7ff9354918d82c668881687a2c3/src/problems/DiskGalaxy/testDiskGalaxy.cpp) | DiskGalaxy stellar populations formed during the run. The reader uses the tagged stellar particles. It excludes mixed old-star and dark-matter particles. A constant Z is an explicit assumption. |

Scalar indices depend on the QUOKKA problem. Neither profile supplies
foreground extinction. The tests use small AMReX files with real grid and
particle layouts, including two levels of refinement. A production galaxy
snapshot has yet to be tested. For a different network, map verified fields
to the NPZ schema or add a reader in [quokka.py](postprocess/quokka.py).

## Read the products

Each original band file has a primary image indexed as `[sky height, x]` and a `SPECTRUM` table.
The linear spatial coordinates are in kpc. The FITS header records the
inclination in degrees (`INCLIN`) and the receding direction (`LOSY`, `LOSZ`).
The vertical coordinate runs from −y at 0° to +z at 90°. The line spectra contain velocity
centres and channel-averaged flux density. The continuum records the received
stellar spectrum over the filter range and the separate response curve.
`summary.json` gives integrated fluxes, units and run settings.
`preview.png` labels the projected coordinates X and h in kpc and the map intensity on a separate colour bar. A scale bar marks a physical length in each panel.

~~~python
from astropy.io import fits

with fits.open("out-disc/hi.fits") as hdus:
    image = hdus[0].data
    spec = hdus["SPECTRUM"].data
    velocity = spec["VELOCITY"]  # km/s
    flux = spec["FLUX"].sum() * hdus[0].header["DV"]  # Jy km/s, channel integral
    print(image.sum(), flux)
~~~

## Run on Gadi

From an existing checkout, run the following on the login node. The
[setup script](examples/setup_gadi.sh) creates a dedicated `.venv-gadi`
using the Python 3.11 module. It installs and checks the dependencies, then
checks the sample fields. It leaves your old `.venv` and any other active
environment intact. An old Python 3.6 environment cannot run this project.

```bash
git pull --ff-only
module load python3/3.11.7
bash examples/setup_gadi.sh
```

Use `.venv-gadi/bin/python` for this project. An NPZ field check needs only
NumPy, and emission lines without attenuation do not import the stellar
filters or the dust model. For the eight-band example, prepare BC03 once
while you have network access. Skip this step if the cache is already present.

```bash
test -f .cache/bc03.npz || .venv-gadi/bin/python -I -m postprocess prepare
```

Alternatively, copy a prebuilt cache to `.cache/bc03.npz` or use
`prepare --archive /path/to/local.tar.gz`. Submit [gadi.pbs](examples/gadi.pbs)
from the repository root, replacing `PROJECT` and the storage mount with
your allocation and the location of your checkout.

```bash
qsub -P PROJECT -l storage=gdata/PROJECT -v INCLINATION=0:45:75:90 examples/gadi.pbs
```

The PBS script requests 32 CPUs and 32 GB on one node, sets BLAS and
OpenMP to one thread per worker, and passes `PBS_NCPUS` to `--ncores`.
The default input is the 1 pc patch and the default angle is 90°.
By default PBS makes all eight images and spectra and both gas cubes.
Set `BANDS=hi:ha` to skip BC03 entirely. An explicit `BANDS` list gets cubes
for every listed band unless `CUBE` selects a subset. Use colon-separated
lists, `CUBE=off` for no cubes or `CUBE=all` for all observed bands.
For four angles (0°, 45°, 75°, 90°), the synthetic patch produces about
37 MB of gas cubes or 1.95 GB of cubes across all eight bands.

~~~bash
# Gas only, no stellar cache required
qsub -P PROJECT -l storage=gdata/PROJECT -v BANDS=hi:ha,INCLINATION=0:45:75:90 examples/gadi.pbs
# All eight cubes per view, after preparing BC03
qsub -P PROJECT -l storage=gdata/PROJECT -v CUBE=all,INCLINATION=0:45:75:90 examples/gadi.pbs
~~~

Output goes to `out-JOBID` in the submission directory. The log reports
elapsed wall time. Use `BEAM=0` for the native projection, or `SAMPLE=disc`
to run the previous whole-disc example with its original 8 arcsec beam.

```bash
qsub -P PROJECT -l storage=gdata/PROJECT -v BEAM=0 examples/gadi.pbs
qsub -P PROJECT -l storage=gdata/PROJECT -v SAMPLE=disc,INCLINATION=0:45:75:90 examples/gadi.pbs
```

To regenerate figures in an existing output directory, pass its path in
`PLOT_DIR`. Substitute your actual job directory for `out-JOBID`. This
runs only the plotting command on the compute node.

```bash
qsub -P PROJECT -l storage=gdata/PROJECT -l ncpus=1,mem=4GB -v PLOT_DIR=out-JOBID examples/gadi.pbs
```

![Eight edge-on maps and their spectra](examples/observation/preview.png)
