#!/bin/bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
export HIPCC=${HIPCC:-/opt/venv/bin/hipcc}
( cd "$root" && bash engine/server2/build.sh && python3 -I check_isa.py --strict engine/server2/libe2.so )
