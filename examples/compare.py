"""Redraw the three PNGs from an existing observation, defaulting to the example."""

import sys
from pathlib import Path

from postprocess.__main__ import main

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        args.insert(0, str(Path(__file__).parent))
    sys.exit(main(["plot", *args]))
