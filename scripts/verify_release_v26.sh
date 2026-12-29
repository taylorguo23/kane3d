#!/bin/sh
set -eu
exec "${PYTHON:-python3}" -B "$(dirname "$0")/verify_kane3d.py" "$@"
