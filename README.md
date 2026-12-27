# postprocess-pipeline

View a Milky Way analogue at four inclinations in H I, Hα, starlight and soft X-rays.
The eight spectral bands have images and full-aperture spectra. Use
`--cube` for a spectrum at each pixel. The soft X-ray image integrates
the intrinsic emission over 0.5–2 keV.

[Data](examples/data) · [PNG figures](examples/png) · [Physical model](MODEL.md)

## Example outputs

The [example runner](examples/run.py) and [Gadi job](examples/gadi.pbs) keep
all results in two folders. Each full run produces three PNGs.

| File | Contents |
|---|---|
| [spectrum.png](examples/png/spectrum.png) | H I and Hα profiles, SDSS and 2MASS continua, in absolute units |
| [nir_xray_radio.png](examples/png/nir_xray_radio.png) | 2MASS J, H, Ks, soft X-rays and H I 21 cm |
| [optical.png](examples/png/optical.png) | RGB, g, r, i, Hα, g−r and r−i |
| [examples/data/](examples/data) | Input NPZ, FITS maps and cubes, spectra in FITS tables, JSON summaries and [colours.csv](examples/data/colours.csv) |

The four inclinations share the same physical and intensity scales in each
image row. The grey strips in the spectrum show the relative filter throughput.
The gaps between near-infrared filters have no sampled continuum.
Radio here means the H I line. The X-ray panel uses a separate synthetic
hot component and only includes hydrogen free–free emission.

![Integrated spectra of the four views](examples/png/spectrum.png)

To redraw the checked-in sample offline, run `python -m postprocess plot examples`
after installing the package. To run the calculation locally after preparing
the BC03 templates, use `python examples/run.py --ncores 4 --tag demo1`.
For the cluster, see [Run on Gadi](#run-on-gadi).

The supplied example includes all four views' maps and integrated spectra,
the edge-on gas cubes and a small input fixture. The runner generates the
100 pc input and both gas cubes at **every** requested angle. Job tags keep
new products separate from the supplied files. For instance, `demo1_i45_hi.fits`
and `demo1_i90_hi.fits` sit side by side in `examples/data/`.
Run `python -m postprocess plot examples --tag demo1` to redraw only that run.

## Scientific figures

Run from the repository root with the QUOKKA dependencies installed. The
[figure script](examples/science.py) reads the supplied 100 pc Milky Way
FITS files and runs two small, synthetic experiments offline. It needs no
BC03 download or production snapshot.

~~~bash
python -m examples.science --tag sci1 --ncores 4
~~~

On Gadi, submit [science.pbs](examples/science.pbs) instead. Use the
project that holds the checkout. The job uses four CPUs and 8 GB for up to
20 minutes. It uses the local `.venv-gadi` or the parent repository's
environment when running from `.cache/p0-test`.

~~~bash
job=$(qsub -P PROJECT -l storage=gdata/PROJECT examples/science.pbs)
echo "$job"
ls examples/png/"${job%%.*}"_*.png  # after the job finishes
~~~

Each run writes five 220 dpi PNGs to `examples/png/`, prefixed by the tag
or numeric PBS job ID. The log is `examples/data/science-$job.log`.
Use `--root` locally or `OUT_ROOT` on Gadi to change the output root.

| Figure | Measurement |
|---|---|
| `galaxy` | SDSS RGB, optically thin H I and attenuated Hα at 0°, 45°, 75° and 90°. Each row shares one intensity scale. |
| `kinematics` | Edge-on position–velocity diagrams and full-aperture line spectra. Integrating over projected X recovers the corresponding edge-on spectrum. |
| `channels` | H I and Hα channel maps at the two H I peaks and the nearest channel to zero. Titles give the actual channel centres. |
| `absorption` | H I loss relative to the thin prediction for a 0.96 pc synthetic patch. Both views use the same gas, 2 km/s channels, zero background and no instrumental smoothing. |
| `calibration` | Birth-mass weights for two synthetic AMReX events and the Hα vacuum wavelength scale compared with the old 457 THz approximation. |

The four patch maps and aperture spectra are saved together in
`examples/data/<tag>_<thin or transfer>_i<angle>_hi.fits`. The patch uses
the kinetic temperature for the spin temperature. The percentage in each
spectrum is the loss of integrated flux over the entire aperture.

## The Milky Way from 10 Mpc

The default example models how the Milky Way might look to an external
observer at 10 Mpc. It includes thin and thick stellar discs, a central
bar and bulge, four idealised spiral arms and a short Local arm. Young stars
trace the ionised gas. The H I and Hα profiles use the same Milky Way
rotation curve, with a circular speed of 236 km/s at 8.15 kpc.

[The model](MODEL.md#1-the-milky-way-example) is a synthetic input generated
by [demo.py](postprocess/demo.py) with seed 42. The maps show projected distances in kpc.
The Sun sets the azimuthal reference for the bar and arms. Use the
[QUOKKA reader](#read-quokka-output) for a simulation snapshot.

![Near-infrared, soft X-ray and radio surface brightness](examples/png/nir_xray_radio.png)

| Quantity | Default full disc | Optional coarse disc |
|---|---:|---:|
| Box size | 33.6 × 33.6 × 4.2 kpc | 33.6 × 33.6 × 4.2 kpc |
| Cell width | 100 pc | 300 pc |
| Grid | 336 × 336 × 42 | 112 × 112 × 14 |
| Gas cells | 4,741,632 | 175,616 |
| Stellar populations | 189,000 | 21,000 |
| H I mass (hydrogen only) | 5.55 × 10⁹ M☉ | 5.55 × 10⁹ M☉ |
| Present stellar mass target | 5.43 × 10¹⁰ M☉ | 5.43 × 10¹⁰ M☉ |
| Stellar birth mass for BC03 | 9.20 × 10¹⁰ M☉ | 9.20 × 10¹⁰ M☉ |
| Mean SFR over 100 Myr | 1.65 M☉/yr | 1.65 M☉/yr |

**On Gadi** use the [PBS instructions](#run-on-gadi). The job creates the
100 pc snapshot on the compute node and reuses it across inclinations and
subsequent submissions. No manual input download is needed.

For a local run, use Python 3.10 or newer. Generate the input once in a
new NPZ file. The gas example works without stellar templates.

~~~bash
git clone https://github.com/ChangqIngovo/postprocess-pipeline.git
cd postprocess-pipeline
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade 'pip>=23'
python -m pip install -e '.[quokka,test]'
python -m postprocess demo galaxy.npz
python -m postprocess check galaxy.npz --dust
python -m postprocess observe galaxy.npz --bands hi ha --pixel-pc 100 --beam 5 --sigma 5 --dust --out out-lines
~~~

For NPZ files alone, `python -m pip install -e .`
is sufficient. The gas lines work offline. For stellar light, prepare the
[original BC03 Padova 1994 Chabrier archive](https://www.bruzual.org/bc03/Original_version_2003/bc03.models.padova_1994_chabrier_imf.tar.gz)
once. The command downloads 71.5 MB, verifies SHA-256 and builds `.cache/bc03.npz`.
It also accepts `--archive /path/to/local.tar.gz`. Run from the repository root
or specify `--ssp /path/to/bc03.npz` for a shared cache.

~~~bash
python -m postprocess prepare
python -m postprocess observe galaxy.npz --bands all --dust --pixel-pc 100 --beam 5 --sigma 5 --ncores 4 --out out-galaxy
python -m pytest -q
~~~

The default PBS camera samples the gas grid at **100 pc per pixel**.
The 5 arcsec Gaussian beam has a **242 pc FWHM** at 10 Mpc. Use
`--beam 0` for an unsmoothed projection. The cell width, pixel width and
PSF FWHM are recorded separately in the FITS headers. The velocity channels
are 5 km/s wide, with instrumental dispersion 5 km/s.

Use `python -m postprocess demo galaxy43.npz --seed 43` for a new realisation.
To split the full disc into four files, run
`python -m postprocess demo split-disc --parts 4` and pass `split-disc` as
one snapshot to `check` and `observe`. The reader requires all four parts.
The smaller [300 pc fixture](examples/data/mw300-s42.npz) can be reproduced with
`python -m postprocess demo coarse.npz --cell-pc 300`.

## Spectral cubes

Use `--bands` for the observations and `--cube` for the bands that need
spatially resolved spectra. With no names after `--cube`, each selected
spectral band gets a cube. The X-ray image has no spectral axis. Omit the flag for the original images and integrated
spectra alone. The first command reproduces the gas example without BC03.
The second needs the stellar templates and saves cubes only for H I, Hα and g.

~~~bash
python -m postprocess observe galaxy.npz --bands hi ha --cube \
    --pixel-pc 100 --beam 5 --sigma 5 --dust --out out-lines-3d
python -m postprocess observe galaxy.npz --bands all --cube hi ha g \
    --pixel-pc 100 --beam 5 --sigma 5 --dust -i 0 45 75 90 --out out-mixed
~~~

Each `<band>_cube.fits` holds a float32 primary array indexed in Python
as `[channel, sky height, x]`. Spatial coordinates are projected kpc.
`SPECTRUM` contains the channel coordinates and the full-aperture flux
density. Summing the cube over both spatial axes reproduces its `FLUX` column.

| Cube | Spectral coordinate | Value per spatial pixel |
|---|---|---|
| [hi_cube.fits](examples/data/i90_hi_cube.fits) | `VELOCITY` in km/s | Jy |
| [ha_cube.fits](examples/data/i90_ha_cube.fits) | `VELOCITY` in km/s | erg/s/cm² per km/s |
| `g`, `r`, `i`, `J`, `H`, `Ks` | `WAVELENGTH` in Å | Stellar flux density in erg/s/cm²/Å before filter weighting |

Each line file also contains `MOMENT0` (integrated line flux per pixel),
`MOMENT1` (mean receding velocity) and `MOMENT2` (observed velocity
dispersion). The last two are in km/s and are NaN in empty pixels or
pixels with absorption below the background. The Hα vacuum reference
is 6564.614 Å. Regenerate old Hα files to update the spectra and WCS together.

Extract the spectrum of the brightest H I pixel and a 5 × 5 aperture in the
included edge-on example. This cube has 138 channels of width 5 km/s and
54 × 348 spatial pixels of width 100 pc including PSF padding.

~~~python
import numpy as np
from astropy.io import fits

with fits.open("examples/data/i90_hi_cube.fits", memmap=True) as f:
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
An H I transfer cube also needs temporary space for a double-precision
copy before beam smoothing (twice the size of the primary data).
`summary.json` records each file's shape, units and size. Run `observe`
on the snapshot to add cubes to a new output folder. The `plot` command
reads existing FITS products and does not reconstruct missing cubes.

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

## Choose the inclination

Set `--inclination` (or `-i`) to one or more angles in degrees. The angle
is measured from the disc normal. Use 0 for face-on, 90 for edge-on
(the default), or any intermediate value, including fractional degrees.

```bash
python -m postprocess check galaxy.npz -i 0 45 75 90 --dust
python -m postprocess observe galaxy.npz --bands hi ha -i 37.5 --pixel-pc 100 --out out-tilted
python -m postprocess observe galaxy.npz --bands all --inclination 0 45 75 90 --dust --pixel-pc 100 --beam 5 --sigma 5 --cube hi ha --out out-views
```

The general-purpose `observe --out out-views` command keeps its existing
per-inclination FITS layout. A single view writes to the requested folder.
The example runner collects the same files in `examples/data/` and names
them by inclination. Each row of a comparison shares a physical field of
view and colour scale.

[Integrated colours (CSV)](examples/data/colours.csv) · [FITS products](examples/data)

At 0°, 45°, 75° and 90°, the H I flux-weighted
velocity dispersions are 11.92, 116.25, 158.40 and 163.95 km/s, respectively.
The optically thin H I flux is 235.569 Jy km/s in every view. The edge-on
profile has peaks at −222.5 and +222.5 km/s.

## Optical light and colours

Use `--bands visible` for the SDSS g, r and i bands alone, or `--bands all`
to include the lines and near-infrared bands. The optical images trace
stellar light. Hα emission is a separate measurement.

![Optical continuum, surface brightness and AB colour maps](examples/png/optical.png)

The cyan circles in the face-on and edge-on SDSS RGB panels mark Earth
at the Sun's position in the mock. Both views rotate about the x axis,
so the marker stays at (X, h) = (+8.15, 0) kpc. Its size is symbolic.

In the face-on column, compare the inclined central bar in the near-infrared
maps with the spiral pattern in Hα and H I. The old stellar discs are
axisymmetric in this model. Only the young stars follow the arms, so the
arms appear much fainter in the optical continuum than in Hα.

Rows show the SDSS colour composite, the g, r and i surface brightnesses,
Hα, then g−r and r−i in AB magnitudes. Annotations marked *total* refer to
the full aperture. In the Milky Way mock with dust, the integrated g−r
changes from 0.538 mag face-on to 0.639 mag edge-on. This depends on the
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
| `spectrum.png` | Velocity profiles and stellar continuum for the available spectral bands |
| `nir_xray_radio.png` | Available near-infrared, soft X-ray and H I images |
| `optical.png` | Available optical images, Hα, RGB and colours |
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
| `xray` | Intrinsic 0.5–2 keV energy flux, erg/s/cm² | Image only |

- Combine groups or individual filters, e.g. `--bands hi ha g Ks`. Names are case-sensitive.
- `all` requires all eight spectral bands and includes the X-ray image when supported. `auto` explicitly selects the bands supported at every requested angle.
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

Each physical NPZ field is a finite, real, one-dimensional array in the units below.
Use one row per **leaf** cell and one row per star particle. These two counts
can differ. The NPZ format assumes these units and cannot detect a silent
unit mismatch. Both coordinates and velocities must be in the galaxy frame.

| Required for | Field names | Units or convention |
|---|---|---|
| Both lines | `gas_x size temp` | x in kpc, cell side in pc, temperature in K |
| H I | `nhi` | Neutral atomic hydrogen per cm³ |
| H I transfer | `gas_x gas_y gas_z`, optional `spin_temp` | All three positions in kpc, spin temperature in K |
| Hα | `nhii ne` | Protons and electrons per cm³ |
| X-rays | `gas_x size` plus `temp ne nhii` or `xray_emissivity` | Hot hydrogen, or precomputed intrinsic free–free emissivity in erg/s/cm³ over 0.5–2 keV |
| Starlight | `star_x birth_mass age star_Z` | x in kpc, initial mass in solar masses, age in Myr, absolute metal mass fraction |

Add the components below for the requested angle. Positions are in kpc and
velocities are in km/s. The x axis is the line of nodes.

| Inclination | Gas lines | Starlight |
|---|---|---|
| 0° | `gas_y vz` | `star_y` |
| Between 0° and 90° | `gas_y gas_z vy vz` | `star_y star_z` |
| 90° | `gas_z vy` | `star_z` |

The X-ray image needs the same gas coordinates as the lines and no velocities.
With no precomputed emissivity, at least one ionised cell at T ≥ 10⁵ K is
required. An explicit `--bands xray` request fails if these inputs are missing.
See the [assumptions](MODEL.md#soft-x-rays) before interpreting this image.

With `--dust`, each sample integrates `av_per_pc` (mag/pc) along the
chosen direction. This requires a complete uniform cubic mesh with all three
gas coordinates, `size` and, for starlight, all three stellar coordinates.
Alternatively, supply a foreground screen in magnitudes (`gas_av` for Hα,
`star_av` for stars) and set the scalar `av_inclination` in degrees. For old
files without this tag, the screen applies only at 90°. A mismatched screen
is rejected. Where both inputs exist, the volume opacity takes precedence.
The H I calculation is independent of dust.

### H I self-absorption

Use `--hi-model transfer` for 21 cm observations. This is the default
for DTypeFront3D and 3D gas catalogues, including the synthetic patch.
The tagged Milky Way example and older inputs without depth default to
`--hi-model thin` for mass checks. Transfer requires all three positions
and only the velocity components listed above.

~~~bash
python -m postprocess observe /path/to/plt00010 --profile dtype3d --bands hi \
    --hi-model transfer --dv 0.2 --cube --out out-21cm
~~~

By default the spin temperature follows `spin_temp` if supplied, or the
kinetic temperature otherwise. Use `--spin-temp 100` for a uniform 100 K.
The default background is 2.725 K. Set `--hi-background 0` to omit it.
`--hi-turbulence` adds a physical dispersion in km/s before transfer.
`--sigma` applies the spectrometer response afterwards.

In transfer mode `hi.fits` includes `TAUPEAK`, the maximum sampled optical
depth per sky pixel before beam and instrumental smoothing. The H I entry
in `summary.json` gives the optically thin flux, the observed-to-thin ratio
and the number of pixels reaching optical depth one. For oblique views
increase `--hi-rays` from 8 to 16 or 32 to check spatial convergence.
See the [transfer model](MODEL.md#21-cm-transfer).

The generator adds a one-element string array `model` with value
`milky-way-v1`. This optional tag sets `OBJECT` and `MODEL` in the FITS
headers and identifies the mock in figures. Other snapshots need no tag.
The former `demo --model disc` spelling is an alias for `--model milky-way`.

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

### DiskGalaxy starlight

The default `--stellar-mode ensemble` assigns each birth event's full SSP
to its low-mass composites. Use it for mean population light. It requires
the complete event, including birth coordinates and evolution stages.
The BC03 cache from `prepare` works in this mode.

Use `--stellar-mode resolved` to follow individual stars. Match
`--individual-mass` to QUOKKA's `particles.min_mass_individual_stars`
(default 9 M☉). This mode requires a separate isochrone library.

~~~bash
python -m postprocess observe /path/to/plt00100 --profile disk --stellar-z 0.02 \
    --stellar-mode resolved --individual-mass 9 --ssp isochrones.npz \
    --bands g Ks --cube --out out-resolved
~~~

Supply increasing NPZ axes `Z` (mass fraction), `age` (Myr), `mass`
(initial M☉, covering 0.08–120) and `wave` (Å). Store
`sed[Z, age, mass, wave]` in L☉/Å **per star**, including zero light
after the end of a track. Sample turnoffs and the mass split finely.
An optional scalar string `library` identifies the spectra in FITS.
DiskGalaxy products record the library's SHA-256 in `SSPSHA`.
An integrated BC03 SSP lacks the mass axis. See the
[IMF and particle conventions](MODEL.md#diskgalaxy-particles).

## Read the products

Every FITS map has a primary image indexed as `[sky height, x]`.
The gas lines and stellar bands also have a `SPECTRUM` table.
The linear spatial coordinates are in kpc. The FITS header records the
inclination in degrees (`INCLIN`) and the receding direction (`LOSY`, `LOSZ`).
The vertical coordinate runs from −y at 0° to +z at 90°. The line spectra contain velocity
centres and channel-averaged flux density. The continuum records the received
stellar spectrum over the filter range and the separate response curve.
`summary.json` gives integrated fluxes, units and run settings.
Each image plate labels the projected coordinates X and h in kpc and the map intensity on a separate colour bar. A scale bar marks a physical length in each panel.

~~~python
from astropy.io import fits

with fits.open("examples/data/i90_hi.fits") as hdus:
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
filters or the dust model. For the full example, prepare BC03 once
while you have network access. Skip this step if the cache is already present.

```bash
test -f .cache/bc03.npz || .venv-gadi/bin/python -I -m postprocess prepare
```

Alternatively, copy a prebuilt cache to `.cache/bc03.npz` or use
`prepare --archive /path/to/local.tar.gz`. Submit [gadi.pbs](examples/gadi.pbs)
from the repository root, replacing `PROJECT` and the storage mount with
your allocation and the location of your checkout.

```bash
job=$(qsub -P PROJECT -l storage=gdata/PROJECT examples/gadi.pbs)
echo "$job"
tail -F "examples/data/mockobs-$job.log"
```

The job requests 32 CPUs, 32 GB and one hour. It uses four views (0°, 45°,
75° and 90°), a 100 pc grid, a 5 arcsec beam, all nine images, eight
integrated spectra and two gas cubes per view. It generates and reuses
`examples/data/mw100-s42.npz`. The old `disc100-s42.npz` cache is ignored.
The existing BC03 library is a shared dependency in `.cache/bc03.npz`.

The live log starts when the job runs. Press Ctrl+C to stop following it.
PBS returns its own resource report to the submission directory. After all
views succeed, locate the products by the numeric part of the job ID.

```bash
id=${job%%.*}
ls -lh examples/data/"${id}"_* examples/png/"${id}"_*
```

For example, `123_i45_hi_cube.fits` is job 123 at 45°. The corresponding
figure is `examples/png/123_spectrum.png`. The example publishes files only
when the whole run succeeds and refuses to replace another run's files.
The default four views require about 218 MB for the gas cubes. All eight
spectral cubes require about 6.93 GB plus maps. Check `lquota` before
submitting. Set `OUT_ROOT=/scratch/PROJECT/$USER/examples` and request
both storage mounts to put the same two folders on scratch.

| PBS setting | Effect |
|---|---|
| `INCLINATION=90` | Edge-on only |
| `BANDS=hi:ha` | Gas lines and their cubes, without BC03 |
| `CUBE=off` or `CUBE=all` | Disable cubes or save all selected spectral cubes |
| `BEAM=0` | Native resolution |
| `SAMPLE=milky-way` | Default 100 pc Milky Way analogue |
| `SAMPLE=coarse` | Same model with 300 pc cells and an 8 arcsec beam |
| `PLOT_DIR=examples,PLOT_TAG=123` | Replot job 123 from its FITS files |

Use colons within lists and commas between PBS variables.

```bash
qsub -P PROJECT -l storage=gdata/PROJECT -v BANDS=hi:ha,INCLINATION=0:90 examples/gadi.pbs
qsub -P PROJECT -l storage=gdata/PROJECT -v PLOT_DIR=examples,PLOT_TAG=123 examples/gadi.pbs
```
