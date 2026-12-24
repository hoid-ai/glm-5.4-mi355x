#!/usr/bin/env bash
set -euo pipefail
engine=${1:?use native, vllm, sglang or tokenspeed}
users=${2:?use 1, 2, 4 or 8}
case "$users" in
  1|2|4|8) ;;
  *) exit 2 ;;
esac
case "$engine" in
  native) model=glm-5.4 ;;
  vllm) model=glm54 ;;
  sglang|tokenspeed) model=zai-org/GLM-5.4 ;;
  *) exit 2 ;;
esac
export HF_HUB_DISABLE_TELEMETRY=1 AIPERF_HTTP_TCP_USER_TIMEOUT=900000
export AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800
exec aiperf profile \
  --scenario agentx \
  --url "$API_URL" \
  --model "$model" \
  --tokenizer "$TOKENIZER" \
  --endpoint-type chat \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --max-context-length 128000 \
  --concurrency "$users" \
  --benchmark-duration 900 \
  --random-seed 42 \
  --extra-inputs ignore_eos:true \
  --extra-inputs temperature:0 \
  --ui simple \
  --output-artifact-dir "$OUT"
