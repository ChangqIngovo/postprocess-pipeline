# postprocess-pipeline

How does the same rotating disc appear in H I, Hα and starlight?
This Python pipeline projects gas cells and stellar populations along the same
line of sight at each requested inclination. Each band yields **one FITS image and one integrated spectrum**.

[Optical maps and colours (PDF)](examples/optical.pdf) ·
[Inclination comparison (PDF)](examples/inclinations.pdf) ·
[Integrated colours (CSV)](examples/colours.csv) ·
[View the eight image–spectrum pairs](examples/observation/preview.png) ·
[Download the synthetic input](examples/disc.npz) ·
[Browse the FITS files](examples/observation) ·
[Read the physical model](MODEL.md)

## Start with the sample

On Gadi, follow the [Gadi setup](#run-on-gadi) before creating an environment.

The sample is an analytic, Milky Way-sized spiral viewed edge-on at 10 Mpc.
It contains 175,616 gas cells of side 300 pc and 21,000 stellar populations.
We set the H I mass to 5 billion solar masses. The measured 21 cm flux of
212.224 Jy km/s recovers that mass. This tests the projection and flux
normalisation independently of the assumptions about star formation.

~~~bash
git clone https://github.com/ChangqIngovo/postprocess-pipeline.git
cd postprocess-pipeline
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade 'pip>=23'
python -m pip install -e '.[quokka,test]'
python -m postprocess check examples/disc.npz
python -m postprocess observe examples/disc.npz --bands hi ha --out out-lines
~~~

Use Python 3.10 or newer. For NPZ files alone, `python -m pip install -e .`
is sufficient. The gas lines work offline. For stellar light, prepare the
[original BC03 Padova 1994 Chabrier archive](https://www.bruzual.org/bc03/Original_version_2003/bc03.models.padova_1994_chabrier_imf.tar.gz)
once. The command downloads 71.5 MB, verifies SHA-256 and builds `.cache/bc03.npz`.
It also accepts `--archive /path/to/local.tar.gz`. Run from the repository root
or specify `--ssp /path/to/bc03.npz` for a shared cache.

~~~bash
python -m postprocess prepare
python -m postprocess observe examples/disc.npz --bands all --dust --beam 8 --sigma 5 --out out-disc
python -m pytest -q
~~~

To generate a different realisation, run `python -m postprocess demo disc43.npz --seed 43`.
The distributed disc uses seed 42. All example products are already in this repository.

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

With `--dust`, the new sample integrates `av_per_pc` (mag/pc) along the
chosen direction. This requires a complete uniform cubic mesh with all three
gas coordinates, `size` and, for starlight, all three stellar coordinates.
Alternatively, supply a foreground screen in magnitudes (`gas_av` for Hα,
`star_av` for stars) and set the scalar `av_inclination` in degrees. For old
files without this tag, the screen applies only at 90°. A mismatched screen
is rejected. Where both inputs exist, the volume opacity takes precedence.
The H I calculation is independent of dust. Regenerate older synthetic files
with `demo` for new views.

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
python -m postprocess observe /path/to/plt00010 --profile dtype3d --bands hi ha --out out-front
python -m postprocess check /path/to/plt00100 --profile disk --stellar-z 0.02
python -m postprocess observe /path/to/plt00100 --profile disk --stellar-z 0.02 --bands g Ks --out out-stars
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

Omit `-v INCLINATION=...` to use the original edge-on view. A single angle,
e.g. `-v INCLINATION=30`, also works. For several angles, the PBS script
generates the comparisons automatically. It loads the same Python module, runs offline on one CPU and
writes to `out-JOBID`. Production snapshots need more memory because the
reader holds the leaf arrays in memory.

To regenerate figures in an existing output directory, pass its path in
`PLOT_DIR`. Substitute your actual job directory for `out-JOBID`. This
runs only the plotting command on the compute node.

```bash
qsub -P PROJECT -l storage=gdata/PROJECT -v PLOT_DIR=out-JOBID examples/gadi.pbs
```

![Eight edge-on maps and their spectra](examples/observation/preview.png)
