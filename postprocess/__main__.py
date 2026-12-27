"""Select supported bands and observe a disc at one or more inclinations."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

CACHE = Path(".cache/bc03.npz")


class Parser(argparse.ArgumentParser):
    """Send bad command-line arguments through the same warning path as bad data."""

    def error(self, message):
        """Stop before any files are created."""
        raise ValueError(message)


def parse(argv):
    """Keep sample generation, SSP preparation, inspection and observation independent."""
    parser = Parser(prog="postprocess", description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    sample = cmds.add_parser("demo", help="generate an external Milky Way mock with 100 pc cells")
    sample.add_argument("file", type=Path)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--parts", type=int, default=1, help="write numbered NPZ parts in a new directory")
    sample.add_argument("--model", choices=["milky-way", "disc", "patch"], default="milky-way")
    sample.add_argument("--cell-pc", type=float, help="gas cell width in pc (disc: 100 by default or 300)")
    prep = cmds.add_parser("prepare", help="cache the BC03 stellar templates")
    prep.add_argument("--archive", type=Path, help="local BC03 tar.gz for offline use")
    prep.add_argument("--ssp", type=Path, default=CACHE)
    plot = cmds.add_parser("plot", help="rebuild figures and optical colours from saved FITS")
    plot.add_argument("folder", type=Path)
    plot.add_argument("--tag", default="", help="run tag or numeric PBS job ID in the flat example")
    check = cmds.add_parser("check", help="list bands allowed by the input fields")
    obs = cmds.add_parser("observe", help="write FITS maps, integrated spectra and optional cubes")
    for cmd in (check, obs):
        cmd.add_argument("file", type=Path)
        cmd.add_argument("--inclination", "-i", type=float, nargs="+", default=[90.0],
                         metavar="DEG", help="inclinations in degrees, 0 face-on to 90 edge-on (default)")
        cmd.add_argument("--profile", choices=["npz", "disk", "dtype3d"], default="npz")
        cmd.add_argument("--stellar-z", type=float, help="assumed stellar metal mass fraction if absent")
        cmd.add_argument(
            "--stellar-mode",
            choices=["ensemble", "resolved"],
            default="ensemble",
            help="DiskGalaxy birth populations or individual stars and low-mass composites",
        )
        cmd.add_argument("--individual-mass", type=float, default=9.0, help="QUOKKA single-star threshold in Msun")
        cmd.add_argument("--hi-model", choices=["thin", "transfer"], help="H I mass tracer or 21 cm transfer")
        cmd.add_argument("--spin-temp", type=float, help="uniform H I spin temperature in K")
        cmd.add_argument("--hi-background", type=float, help="background brightness in K (default 2.725)")
        cmd.add_argument("--hi-turbulence", type=float, default=0.0, help="H I turbulent dispersion in km/s")
        cmd.add_argument("--hi-rays", type=int, default=8, help="rays per finest cell in tilted H I views")
        cmd.add_argument("--dust", action="store_true", help="use foreground extinction for H-alpha and starlight")
        cmd.add_argument("--ssp", type=Path, default=CACHE)
    obs.add_argument("--bands", nargs="+", help="hi ha visible nir g r i J H Ks xray, all or auto")
    obs.add_argument("--cube", nargs="*", metavar="BAND",
                     help="also write spectral cubes for named bands or, with no names, all observed bands")
    obs.add_argument("--ncores", type=int, default=1, help="total CPU worker budget, 1 to 32")
    obs.add_argument("--out", type=Path, default=Path("out"))
    obs.add_argument("--distance", type=float, default=10, help="Mpc")
    obs.add_argument("--pixel-pc", type=float, help="pixel size in pc, default fits ~320 pixels")
    obs.add_argument("--beam", type=float, default=0, help="common PSF FWHM in arcsec")
    obs.add_argument("--dv", type=float, default=5, help="channel width in km/s")
    obs.add_argument("--sigma", type=float, default=0, help="instrumental line dispersion in km/s")
    return parser.parse_args(argv)


def hi_options(args, data):
    """Choose a mass diagnostic or a background-subtracted observation."""
    specified = args.spin_temp is not None or args.hi_background is not None
    if args.hi_model is None:
        volume = "gas_y" in data and "gas_z" in data and not hasattr(args, "model")
        args.hi_model = "transfer" if volume or specified or "spin_temp" in data else "thin"
    if not math.isfinite(args.hi_turbulence) or args.hi_turbulence < 0:
        raise ValueError("--hi-turbulence must be finite and non-negative")
    if args.hi_model == "thin":
        if specified:
            raise ValueError("--spin-temp and --hi-background require --hi-model transfer")
        print("H I    optically thin mass tracer, no self-absorption")
        if "gas_y" not in data or "gas_z" not in data:
            print("21 cm transfer requires gas_x, gas_y and gas_z.")
        return
    if args.hi_background is None:
        args.hi_background = 2.725  # local CMB, Fixsen 2009
    if not math.isfinite(args.hi_background) or args.hi_background < 0 or args.hi_rays < 1:
        raise ValueError("use a non-negative --hi-background and positive --hi-rays")
    if args.spin_temp is not None and (not math.isfinite(args.spin_temp) or args.spin_temp <= 0):
        raise ValueError("--spin-temp must be finite and positive")
    args.spin_source = "spin_temp" if "spin_temp" in data else "temp"
    if args.spin_temp is not None:
        args.spin_source = "uniform"
    print(f"H I    21 cm transfer, Ts from {args.spin_source}, background {args.hi_background:g} K")


def line(data, band, args):
    """Integrate the profile over channels spanning at least eight Gaussian widths."""
    import numpy as np

    from . import lines

    weights = lines.flux(data, band, args.distance)
    if args.dust and band == "ha":
        from .stars import transmission

        weights *= transmission(lines.HA_REST_AA, data["gas_av"])  # CCM89 at line centre
    active = weights > 0
    if not active.any():
        active = np.ones_like(active)  # a physically dark line still has a velocity axis
    gas = {key: data[key][active].astype(float) for key in ("vy", "temp")}
    thermal = np.sqrt(lines.KB * gas["temp"] / lines.MH) / 1e5  # Ma et al. arXiv:2601.22656, §3.3
    sigma = math.hypot(args.sigma, args.hi_turbulence) if band == "hi" else args.sigma
    edges = lines.velocity_edges(gas["vy"], np.hypot(thermal, sigma), args.dv)
    centers = (edges[1:] + edges[:-1]) / 2  # velocity samples in km/s
    spectrum = lines.profile(gas, weights[active], edges, sigma, args.workers)
    return weights, centers, spectrum, edges, sigma


def observe(snapshot, bands, args, folder, grid):
    """Compute all selected products on a single spatial grid and record their units."""
    import numpy as np

    from . import image, lines, output, stars, view

    has_lines = any(b in ("hi", "ha") for b in bands)
    gas = has_lines or "xray" in bands
    filters = [b for b in bands if b in stars.FILTERS]
    angle = args.inclination
    data = view.project(snapshot, angle, gas, bool(filters), velocity=has_lines)
    if args.dust and "av_per_pc" in snapshot and ("ha" in bands or filters):
        from . import extinction

        data.update(extinction.columns(snapshot, angle, "ha" in bands, bool(filters), args.workers))
    fwhm = np.deg2rad(args.beam / 3600) * args.distance * 1000  # small-angle FWHM in kpc
    pixel = None if args.pixel_pc is None else args.pixel_pc / 1000  # pc to kpc
    if pixel is not None and 0 < fwhm < 2 * pixel:
        raise ValueError("beam is undersampled. Reduce --pixel-pc to at most half the FWHM")
    edges = image.grid(data, gas, bool(filters), pixel, fwhm, angle)
    continuum = {}
    if filters:
        print(f"{angle:g} deg    Computing stellar spectra", flush=True)
        continuum = stars.continuum(data, filters, grid, args.distance, args.dust, args.workers)
    args.map_pixel_pc = float((edges[0][1] - edges[0][0]) * 1000)  # kpc to pc
    args.beam_pc = float(fwhm * 1000)  # physical FWHM in pc
    if gas:
        args.cell_min_pc = float(np.min(snapshot["size"]))
        args.cell_max_pc = float(np.max(snapshot["size"]))
    meta = {"settings": vars(args), "bands": {}}
    if "ha" in bands:
        excluded = (data["temp"] < lines.HA_MIN) | (data["temp"] > lines.HA_MAX)
        meta["ha_excluded_cells"] = int(excluded.sum())  # report the model's temperature cut
    if "xray" in bands:
        args.xray_model = "input" if "xray_emissivity" in data else "H free-free"
    for band in bands:
        path = folder / f"{band}.fits"
        if band == "hi" and args.hi_model == "transfer":
            from . import hi

            meta["bands"][band] = hi.observe(snapshot, data, edges, fwhm, args, path)
            continue
        is_line = band in ("hi", "ha")
        if is_line:
            weights, axis, flux, velocity_edges, line_sigma = line(data, band, args)
            response = None
        elif band == "xray":
            weights = lines.xray(data, args.distance)
            axis = flux = response = None  # image integrated over the soft X-ray band
        else:
            weights, axis, flux, response = continuum[band]
        pixels = image.render(data, weights, band not in filters, edges, fwhm, angle, args.workers)
        if (flux is not None and not np.isfinite(flux).all()) or not np.isfinite(pixels).all():
            raise ValueError(f"non-finite prediction for {band}. Check units")
        if not np.isclose(pixels.sum(), weights.sum(), rtol=1e-7, atol=0):
            raise ValueError(f"lost flux in {band}. Check the pixel scale")
        product = output.write(path, band, pixels, edges, axis, flux, response, args)
        meta["bands"][band] = product
        if band in args.cube:
            from . import cube, ppv

            if is_line:
                blocks = ppv.blocks(data, weights, edges, velocity_edges, line_sigma, angle, args.workers)
            else:
                blocks = stars.blocks(data, band, grid, args.distance, args.dust, edges, args.workers)
            sigma = image._sigma(fwhm) / (edges[0][1] - edges[0][0])  # spatial PSF in pixels
            product["cube"] = cube.write(path, blocks, sigma)
            print(f"{angle:g} deg    {band}_cube.fits    {product['cube']['shape']}", flush=True)
    (folder / "summary.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")


def run(args):
    """Require an explicit selection and publish the output directory only on success."""
    if args.action == "plot":
        from .plots import plot

        if args.tag and not args.tag.replace("-", "").isalnum():
            raise ValueError("use letters, digits or hyphens for the run tag")
        plot(args.folder, args.tag + "_" if args.tag else "")
        return
    if args.action == "prepare":
        from . import ssp

        ssp.prepare(args.ssp, args.archive)
        print(f"Saved stellar templates to {args.ssp}")
        return
    if args.action == "demo":
        from . import demo, inputs, patch

        if args.model != "patch":
            data = demo.galaxy(args.seed, demo.CELL_PC if args.cell_pc is None else args.cell_pc)
        else:
            data = patch.patch(args.seed, patch.CELL_PC if args.cell_pc is None else args.cell_pc)
        inputs.save(args.file, data, args.parts)
        print(f"Saved synthetic {args.model} to {args.file} "
              f"({data['size'].size:,} cells, {data['size'][0]:g} pc each)")
        return
    from . import inputs, parallel

    if args.action == "observe":
        parallel.check_cores(args.ncores)
    if args.stellar_mode == "resolved" and args.profile != "disk":
        raise ValueError("--stellar-mode resolved requires --profile disk")
    data = inputs.read(args.file, args.profile, args.stellar_z, args.stellar_mode)
    if "model" in data:
        from . import demo
        if data["model"].size == 1 and data["model"].item() == demo.MODEL:
            args.target = "Milky Way (mock)"
            args.model = demo.MODEL
            print(f"Target    {args.target}")
    if args.profile == "disk":
        print(f"DiskGalaxy    {args.stellar_mode}, stars formed during the run only")
    if "nhi" in data:
        hi_options(args, data)
    if args.stellar_z is not None:
        print(f"Assuming a uniform stellar metal mass fraction of {args.stellar_z:g}")
    angles = list(dict.fromkeys(args.inclination))
    common = dict.fromkeys(inputs.GROUPS, "")
    for angle in angles:
        status = inputs.assess(data, args.dust, angle, args.hi_model, args.spin_temp)
        print(f"Inclination {angle:g} deg")
        for group, reason in status.items():
            print(f"{group:8s}  {' '.join(inputs.GROUPS[group]):9s}  {reason or 'fields ready'}")
            if reason and not common[group]:
                common[group] = reason if reason == inputs.NO_HOT else f"{angle:g} deg, {reason}"
    if args.action == "check":
        if args.stellar_mode == "resolved" and not common["visible"]:
            from . import stars

            grid = stars.load(args.ssp, args.individual_mass)
            stars._sources(data, grid, 1.0, False)
        elif not args.ssp.is_file() and not common["visible"]:
            print("Stellar templates absent. Run 'python -m postprocess prepare' before observing stars.")
        if all(common.values()):
            raise ValueError("no supported bands common to these views")
        return
    bands = inputs.choose(args.bands, common)
    if args.cube is None:
        args.cube = []
    elif args.cube in ([], ["all"]):
        args.cube = [b for b in bands if b in inputs.SPECTRAL]
        if not args.cube:
            raise ValueError("X-ray is an integrated image only. No spectral cube available.")
    else:
        args.cube = inputs.choose(args.cube, common)
        if "xray" in args.cube:
            raise ValueError("X-ray is an integrated image only. No spectral cube available.")
        if not set(args.cube).issubset(bands):
            raise ValueError("--cube must be a subset of the observed --bands")
    for key in ("distance", "dv", "pixel_pc", "beam", "sigma"):
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value < 0 or
                                  (value == 0 and key not in ("beam", "sigma"))):
            raise ValueError(f"invalid --{key.replace('_', '-')} value")
    if args.out.exists():
        raise ValueError(f"{args.out} already exists. Set --out to a new directory")
    print("Selected", " ".join(bands))
    if args.dust and bands == ["hi"]:
        print("Dust has no effect on the H I line.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    from . import stars
    from .plots import plot

    grid = None
    if any(b in stars.FILTERS for b in bands):
        cut = args.individual_mass if args.stellar_mode == "resolved" else None
        grid = stars.load(args.ssp, cut)
        args.library = grid["library"]
        if args.profile == "disk":
            from .ssp import checksum

            args.ssp_sha256 = checksum(args.ssp)

    views = min(len(angles), args.ncores, 4)  # bound simultaneous projected grids
    workers = args.ncores // views  # split a single budget across the active views
    print(f"Using {views} concurrent view(s) with {workers} worker(s) per view", flush=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        folder = Path(tmp) / "products"
        print(f"Temporary products {folder.resolve()}    Final output {args.out.resolve()}", flush=True)

        def render_view(angle):
            """Keep each view's FITS files private until the whole run succeeds."""
            label = f"i{angle:g}" if angle.is_integer() else f"i{angle}"
            target = folder if len(angles) == 1 else folder / label
            target.mkdir(parents=True)
            settings = argparse.Namespace(**vars(args))
            settings.inclination = angle
            settings.workers = workers
            settings.out = args.out / target.relative_to(folder)
            observe(data, bands, settings, target, grid)
            return angle

        for angle in parallel.map_batches(render_view, angles, views):
            print(f"Computed {angle:g} deg", flush=True)
        print("Rendering figures", flush=True)
        plot(folder)  # Matplotlib is confined to the main thread
        folder.rename(args.out)
    print(f"Saved {len(bands)} bands at {len(angles)} inclination(s) to {args.out}")


def main(argv=None):
    """Return exit status 2 with a single warning for invalid data or options."""
    try:
        if sys.version_info < (3, 10):
            raise ValueError("Python 3.10+ required. On Gadi run 'bash examples/setup_gadi.sh'.")
        args = parse(argv)
        if args.action == "observe" and args.ncores > 1 and "numpy" not in sys.modules:
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[name] = "1"  # avoid a second BLAS pool under each worker
        import numpy as np

        with np.errstate(invalid="raise", divide="raise", over="raise"):
            run(args)
    except ModuleNotFoundError as exc:
        print(f"WARNING: {exc}. From the repository root run "
              f"{sys.executable} -m pip install -e '.[quokka,test]'", file=sys.stderr)
        return 2
    except (ValueError, OSError, EOFError, BadZipFile, ArithmeticError, TypeError) as exc:
        print(f"WARNING: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
