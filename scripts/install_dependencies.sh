#!/usr/bin/env bash
set -euo pipefail
# Source setupvars.sh from the installed legacy runtime first, in your shell.
python -m pip install -e .
python -c 'from openvino.runtime import Core,get_version; print(get_version(), Core().available_devices)'
