#!/bin/bash
# Real target verification with adaptive drafting.
set -euo pipefail
ROOT=$(dirname "$(realpath "$0")")
W=${WEIGHTS:-/weights}
REV=e123c583d8cea643b7fec941d9b4b925a4ca4c2b
S="$ROOT/engine/server2"
P=${PORT:-30000}
O=${OPENAI_PORT:-8000}
[[ "$P" != "$O" ]] || exit 2
# Discard inherited feature flags.
for var in "${!E2_@}"; do unset "$var"; done
source "$ROOT/settings.sh"
if (( $# )); then
    echo 'Run without arguments for normal target verification.' >&2
    exit 2
fi
frontend=("$ROOT/openai_front.py")
api=(/opt/venv/bin/python3 -Bu "$S/server.py" --lib "$S/libe2.so" --weights "$W" --host 127.0.0.1 --port "$P" --context 128000 --threads 48 --kv-len 1376256 --max-rows 8192 --chunk 4096 --active 8 --drafts 7 --byte-decode)
chat=(/opt/venv/bin/python3 -Bu "${frontend[@]}" --engine "http://127.0.0.1:$P" --tokenizer "$W" --host 127.0.0.1 --port "$O")
if [[ ${DRY:-0} == 1 ]]; then
    printf '%q ' "${api[@]}";echo
    if ((O)); then printf '%q ' "${chat[@]}";echo;fi
    exit
fi
[[ -s "$S/libe2.so" ]] || bash "$ROOT/build.sh"
count=$(rocminfo 2>/dev/null | grep -cE '^ *Name: +gfx950' || true)
[[ "$count" == 8 ]] || { echo 'Expected eight visible gfx950 GPUs.' >&2; exit 1; }
if [[ ! -f "$W/.complete-$REV" && "$(cat "$W/.revision" 2>/dev/null || true)" != "$REV" ]];then
    mkdir -p "$W"
    free=$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9)
    have=$(du -sBG "$W" | cut -f1 | tr -dc 0-9)
    ((free+have>=800)) || { echo 'Allocate at least 800 GiB for weights.' >&2;exit 1; }
    HF_HUB_DISABLE_TELEMETRY=1 HF_XET_HIGH_PERFORMANCE=1 hf download zai-org/GLM-5.4 --revision "$REV" --local-dir "$W" --max-workers 32
    touch "$W/.complete-$REV"
fi
[[ -s "$W/model.safetensors.index.json" && -s "$W/tokenizer.json" && -s "$W/chat_template.jinja" ]] || { echo 'Incomplete weights.' >&2; exit 1; }
"${api[@]}" & server=$!
stop(){
    kill "$server" ${bridge:-} 2>/dev/null || true
    wait || true
}
trap stop EXIT
trap 'exit 143' TERM INT
if ((O)); then "${chat[@]}" & bridge=$!;fi
while true;do
    kill -0 "$server"
    [[ "$O" == 0 ]] || kill -0 "$bridge"
    if curl -fs --max-time 3 "http://127.0.0.1:$P/health" >/dev/null; then
        if [[ "$O" == 0 ]] || curl -fs --max-time 3 "http://127.0.0.1:$O/health" >/dev/null;then break;fi
    fi
    sleep 1
done
echo "Ready, local port $P. Chat port $O (0 means off)."
wait -n
