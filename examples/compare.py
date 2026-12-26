"""Rebuild figures from existing FITS, including optical-only selections."""

import sys

from postprocess.__main__ import main

if __name__ == "__main__":
    sys.exit(main(["plot", *sys.argv[1:]]))
