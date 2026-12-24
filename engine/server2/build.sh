#!/usr/bin/env bash
# Run on the target host. Headers are resolved relative to this file.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
root=$(dirname "$here")
flags=(-DE2_MULTI_A=1 -DE2_MERGE_A=1 -DE2_RECEIVE_O=1 -DUSERS=1 -DFOUR_ROWS=8 -DFOUR_FRESH_TID=1 -DHEAD_DEPTH=12 -DPFN=4096 -DFOUR_RANKED8=1 -DFOUR_FIXED -DFOUR_PACKED_ROUTER=1 -DE2_UPLOAD=1 -DE2_SPLIT_SEAM=1 -DE2_SMALL_DOWN=1 -DE2_GROUP8=1 -DE2_DUAL=1 -DE2_PANEL=1 -DE2_FINAL_SPLIT=1 -DE2_EH_PIPE=1 -DE2_LOSSLESS_HEAD=1 -DE2_SHARD_EH=1 -Xclang -target-feature -Xclang -packed-fp32-ops -std=c++17 -O3 -ffp-contract=off -w -pthread --offload-arch=gfx950 \
    -I"$root" -I"$root/m12"  -fPIC)
objects=$(mktemp -d "$here/.objects.XXXXXX")
trap 'rm -f "$objects/two.o" "$objects/backend.o" "$objects/device.o"; rmdir "$objects"' EXIT
"${HIPCC:-hipcc}" "${flags[@]}" -DMAX_ROWS=7 -c "$here/backend.hip" -o "$objects/backend.o"
"${HIPCC:-hipcc}" "${flags[@]}" -DMAX_ROWS=8 -mllvm -disable-machine-licm -DFOUR_SHORTLIST=1 -DFOUR_EARLY_ROUTER=1 -DFOUR_ROTATE_PANEL=1 -DFOUR_O_LDS=1 -c "$root/four/device.hip" -o "$objects/device.o"
"${HIPCC:-hipcc}" "${flags[@]}" -DMAX_ROWS=8 -UUSERS -DUSERS=2 -mllvm -disable-machine-licm -c "$root/two/device.hip" -o "$objects/two.o"
"${HIPCC:-hipcc}" --offload-arch=gfx950 -pthread -shared "$objects/two.o" "$objects/backend.o" "$objects/device.o" -o "${1:-$here/libe2.so}"
