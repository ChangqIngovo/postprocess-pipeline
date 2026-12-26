"""Observe the Milky Way analogue and publish one flat data folder and one PNG folder."""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from postprocess.__main__ import main


def snapshot(data, coarse):
    """Publish a complete NPZ even if two jobs generate the same seed together."""
    path = data / ("mw300-s42.npz" if coarse else "mw100-s42.npz")
    if not path.exists():
        with TemporaryDirectory(dir=data) as tmp:
            new = Path(tmp) / path.name
            if main(["demo", str(new), "--cell-pc", "300" if coarse else "100"]):
                raise ValueError("could not generate the Milky Way analogue")
            try:
                path.hardlink_to(new)
            except FileExistsError:
                pass  # another job finished first
    return path


def publish(source, root, prefix):
    """Keep the job and angle in filenames and fix relative paths in each summary."""
    data, png = root / "data", root / "png"
    png.mkdir(exist_ok=True)
    files = {}
    for summary in source.rglob("summary.json"):
        meta = json.loads(summary.read_text())
        name = prefix + "i" + str(meta["settings"]["inclination"]).removesuffix(".0") + "_"
        meta["settings"]["out"] = str(data)
        for product in meta["bands"].values():
            if "cube" in product:
                product["cube"]["file"] = name + product["cube"]["file"]
        summary.write_text(json.dumps(meta, indent=2) + "\n")
        for path in [summary, *summary.parent.glob("*.fits")]:
            files[path] = data / (name + path.name)
    for path in source.glob("*.png"):
        files[path] = png / (prefix + path.name)
    colours = source / "colours.csv"
    if colours.exists():
        files[colours] = data / (prefix + colours.name)

    # All files share a filesystem. Link instead of copying multi-GB cubes.
    created = []
    try:
        for path, target in files.items():
            target.hardlink_to(path)
            created.append(target)
    except OSError:
        for path in created:
            path.unlink()
        raise
    print(f"Data   {data}/{prefix}*")
    print(f"Plots  {png}/{prefix}*.png")


def run():
    """Use four views, 100 pc pixels and two gas cubes by default."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--tag", default=datetime.now().strftime("run%Y%m%d-%H%M%S"))
    parser.add_argument("--sample", choices=["milky-way", "disc", "coarse"], default="milky-way")
    parser.add_argument("--ncores", default=os.environ.get("PBS_NCPUS", "1"))
    parser.add_argument("--inclination", "-i", nargs="+", default=["0", "45", "75", "90"])
    parser.add_argument("--bands", nargs="+", default=["all"])
    parser.add_argument("--cube", nargs="+", help="hi ha by default for all bands, or off")
    parser.add_argument("--beam")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9-]+", args.tag):
        parser.error("use letters, digits or hyphens for the run tag")
    prefix = args.tag + "_"
    data = args.root / "data"
    if any(data.glob(prefix + "*")) or any((args.root / "png").glob(prefix + "*")):
        parser.error(f"outputs for {args.tag} already exist. Choose another --tag")
    data.mkdir(parents=True, exist_ok=True)
    coarse = args.sample == "coarse"
    path = snapshot(data, coarse)
    camera = ["--beam", args.beam or ("8" if coarse else "5")]
    if not coarse:
        camera += ["--pixel-pc", "100"]
    cubes = args.cube or (["hi", "ha"] if args.bands == ["all"] else ["off"])
    with TemporaryDirectory(dir=data) as tmp:
        out = Path(tmp) / "observation"
        command = ["observe", str(path), "--ncores", args.ncores, "-i", *args.inclination,
                   "--bands", *args.bands, "--dust", *camera, "--sigma", "5", "--out", str(out)]
        if cubes != ["off"]:
            command += ["--cube", *cubes]
        status = main(command)
        if status:
            return status
        publish(out, args.root, prefix)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run())
    except (OSError, ValueError) as exc:
        sys.exit(f"WARNING: {exc}")
