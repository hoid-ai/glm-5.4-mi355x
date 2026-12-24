#!/usr/bin/env bash
set -euo pipefail
export TOKENIZERS_PARALLELISM=false
export BIND=${BIND:?}
python3 -c 'import ipaddress, sys
if not ipaddress.ip_address(sys.argv[1]).is_loopback:
    raise SystemExit("Use a loopback IP address")' "$BIND"
exec python3 "$ADAPTER" --engine "$ENGINE_URL" --port "$CHAT_PORT" --tokenizer "$TOKENIZER" \
  --max-context 128000 --margin 0 --log "$FRONT_LOG"
