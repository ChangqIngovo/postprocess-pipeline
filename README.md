# postprocess-pipeline

How does the same rotating disc appear in H I, Hα and starlight?
This Python pipeline projects gas cells and stellar populations along the same
line of sight. Each band yields **one FITS image and one integrated spectrum**.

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

## Choose a measurement

| Selection after `--bands` | Map per pixel | Full-aperture spectrum |
|---|---|---|
| `hi` | Velocity-integrated H I 21 cm flux, Jy km/s | Flux density in Jy against velocity in km/s |
| `ha` | Hα line flux, erg/s/cm² | Flux per km/s against velocity in km/s |
| `visible` | SDSS `g r i` flux densities, Jy | Stellar continuum in erg/s/cm²/Å against wavelength in Å |
| `nir` | 2MASS `J H Ks` flux densities, Jy | Stellar continuum in the same units |

- Combine groups or individual filters, e.g. `--bands hi ha g Ks`. Names are case-sensitive.
- `all` requires every band. `auto` explicitly selects the subset supported by the fields.
  If this includes starlight the SSP cache is still required.
- `check` lists available fields and explains each exclusion. Run it with the same
  `--dust`, `--profile` and `--stellar-z` options as the observation.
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
| Both lines | `gas_x gas_z size vy temp` | x, z in kpc, cubic cell side in pc, receding velocity in km/s, kinetic temperature in K |
| H I | `nhi` | Number of neutral atomic H atoms per cm³ |
| Hα | `nhii ne` | Protons and electrons per cm³ |
| Starlight | `star_x star_z birth_mass age star_Z` | x, z in kpc, initial mass in solar masses, age in Myr, absolute metal mass fraction |
| Hα with `--dust` | `gas_av` | Foreground visual extinction to each gas cell in mag |
| Starlight with `--dust` | `star_av` | Foreground visual extinction to each star in mag |

The sample also contains `gas_y` and `star_y`. Only the sample generator needs depth
to compute extinction. Use `--stellar-z 0.02` only to assume a single stellar
metal mass fraction when `star_Z` is missing. It will not override measured values.

## Read QUOKKA output

Run `check` before processing a plotfile. The two profiles follow
[QUOKKA at ee7e2ed](https://github.com/quokka-astro/quokka/tree/ee7e2ed807e8f7ff9354918d82c668881687a2c3).
They require a three-dimensional Cartesian AMReX plotfile in CGS with
`metadata.yaml`. The reader retains the plotfile coordinates. The disc must
already lie in the x–y plane. The observer is on the negative y axis.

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

Each file has a primary image indexed as `[z, x]` and a `SPECTRUM` table.
The linear spatial coordinates are in kpc. The line spectra contain velocity
centres and channel-averaged flux density. The continuum records the received
stellar spectrum over the filter range and the separate response curve.
`summary.json` gives integrated fluxes, units and run settings.
`preview.png` uses an independent asinh stretch in each band.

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
qsub -P PROJECT -l storage=gdata/PROJECT examples/gadi.pbs
```

The PBS script loads the same Python module, runs offline on one CPU and
writes to `out-JOBID`. Production snapshots need more memory because the
reader holds the leaf arrays in memory.

![Eight edge-on maps and their spectra](examples/observation/preview.png)
