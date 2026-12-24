#!/usr/bin/env bash
# CPU protocol and scheduler checks. No GPU or checkpoint required.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
scratch=$(mktemp -d "$here/.protocol-test.XXXXXX")
trap 'rm -f "$scratch/mock.so"; rmdir "$scratch"' EXIT
g++ -O2 -std=c++20 -I"$here/mock" -x c++ "$here/backend.hip" -fPIC -shared -pthread -o "$scratch/mock.so"
( cd "$scratch" && timeout 20 python3 -B "$here/mock_test.py" )
( cd "$scratch" && E2_FUSED_HANDOFF=1 E2_HEAD_HANDOFF=1 timeout 20 python3 -B "$here/mock_test.py" )
python3 -B "$here/test_pool.py"
python3 -B "$here/test_core.py"
python3 -B "$here/test_http.py"
