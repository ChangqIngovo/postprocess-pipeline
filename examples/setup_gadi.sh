#!/bin/bash
# Run from a Gadi login shell. Install only into the project environment.
set -eo pipefail
cd "$(dirname "$0")/.."
if type module >/dev/null 2>&1; then
    module load python3/3.11.7
fi
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
set -u
# Resolve the base Python even if an unrelated virtual environment is active.
base=$(python3.11 -I -c 'import sys; print(sys._base_executable)') || {
    echo "Load python3/3.11.7 before running this script." >&2
    exit 2
}
py=.venv-gadi/bin/python
if [[ ! -e .venv-gadi ]]; then
    "$base" -I -m venv .venv-gadi
fi
"$py" -I -c '
import sys
if sys.version_info[:2] != (3, 11) or sys.prefix == sys.base_prefix:
    sys.exit("Expected a Python 3.11 virtual environment in .venv-gadi")
print(sys.executable, sys.version)
'
"$py" -m pip install --upgrade 'pip>=23'
"$py" -m pip install -e '.[quokka,test]'
"$py" -m pip check
# Check the small fixture here. The PBS job builds the full 100 pc galaxy.
"$py" -m postprocess check examples/data/mw300-s42.npz
