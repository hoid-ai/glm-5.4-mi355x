#!/usr/bin/env bash
set -euo pipefail
engine=${1:?use native, vllm, sglang or tokenspeed}
users=${2:?use 1, 2, 4 or 8}
case "$users" in
  1|2|4|8) ;;
  *) exit 2 ;;
esac
# Synthetic acceptance for benchmarking only. Never expose these endpoints.
: "${WEIGHTS:?}" "${PORT:?}" "${BIND:?}"
python3 -c 'import ipaddress, sys
if not ipaddress.ip_address(sys.argv[1]).is_loopback:
    raise SystemExit("Use a loopback IP address")' "$BIND"
case "$engine" in
  native)
    source "$SETTINGS"
    export E2_FIXED_FUSED=1 E2_FIXED_PAIR=1
    exec python3 -Bu "$SERVER" --weights "$WEIGHTS" --context 128000 --kv-len 1376256 --max-rows 8192 --threads 48 --chunk 4096 --active 8 --drafts 3 --port "$PORT" --byte-decode --force-al 2.98 --al-seed 42
    ;;
  sglang)
    case "$users" in
      1|4) drafts=7 accepted=3.92 ;;
      *) drafts=3 accepted=2.98 ;;
    esac
    exec env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 SGLANG_TIMEOUT_KEEP_ALIVE=900 SGLANG_USE_AITER=1 SGLANG_SET_CPU_AFFINITY=0 ROCM_QUICK_REDUCE_QUANTIZATION=NONE SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 SGLANG_SIMULATE_ACC_LEN="$accepted" SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token python3 -m sglang.launch_server --model-path "$WEIGHTS" --served-model-name zai-org/GLM-5.4 --host "$BIND" --port "$PORT" --trust-remote-code --tensor-parallel-size 8 --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend triton --dsa-decode-backend triton --chunked-prefill-size 16384 --disable-prefill-cuda-graph --speculative-algorithm EAGLE --speculative-num-steps "$drafts" --speculative-eagle-topk 1 --speculative-num-draft-tokens "$((drafts + 1))" --watchdog-timeout 1800 --random-seed 42 --enable-cache-report --enable-metrics --enable-aiter-allreduce-fusion --disable-hybrid-swa-memory --mem-fraction-static 0.80 --max-running-requests 8 --cuda-graph-max-bs-decode 8
    ;;
  tokenspeed)
    case "$users" in
      1|2) exec env HSA_NO_SCRATCH_RECLAIM=1 HOME="$HOME" ts serve "$WEIGHTS" --trust-remote-code --host "$BIND" --port "$PORT" --ep-size 1 --max-model-len 131072 --max-num-seqs 4 --chunked-prefill-size 8192 --max-prefill-tokens 8192 --gpu-memory-utilization 0.92 --enable-prefix-caching --disable-kvstore --enable-startup-requests --sampling-backend greedy --speculative-algorithm MTP --served-model-name zai-org/GLM-5.4 --reasoning-parser passthrough --tool-call-parser plain --synthetic-acceptance-length 3.92 --tensor-parallel-size 8 --decode-monokernel --speculative-eagle-topk 1 --speculative-num-steps 7 --speculative-num-draft-tokens 8 ;;
      4) exec env HSA_NO_SCRATCH_RECLAIM=1 HOME="$HOME" ts serve "$WEIGHTS" --trust-remote-code --host "$BIND" --port "$PORT" --ep-size 1 --max-model-len 131072 --max-num-seqs 16 --chunked-prefill-size 8192 --max-prefill-tokens 8192 --gpu-memory-utilization 0.92 --enable-prefix-caching --disable-kvstore --enable-startup-requests --sampling-backend greedy --speculative-algorithm MTP --served-model-name zai-org/GLM-5.4 --reasoning-parser passthrough --tool-call-parser plain --synthetic-acceptance-length 3.92 --tensor-parallel-size 8 --decode-monokernel --speculative-eagle-topk 1 --speculative-num-steps 7 --speculative-num-draft-tokens 8 ;;
      8) exec env HSA_NO_SCRATCH_RECLAIM=1 HOME="$HOME" ts serve "$WEIGHTS" --trust-remote-code --host "$BIND" --port "$PORT" --ep-size 1 --max-model-len 131072 --max-num-seqs 16 --chunked-prefill-size 8192 --max-prefill-tokens 8192 --gpu-memory-utilization 0.92 --enable-prefix-caching --disable-kvstore --enable-startup-requests --sampling-backend greedy --speculative-algorithm MTP --served-model-name zai-org/GLM-5.4 --reasoning-parser passthrough --tool-call-parser plain --synthetic-acceptance-length 2.98 --tensor-parallel-size 8 --decode-monokernel --speculative-eagle-topk 1 --speculative-num-steps 3 --speculative-num-draft-tokens 4 ;;
    esac
    ;;
  vllm)
    export SLOTS=16 TUNED=1
    K=7
    AL=3.92
    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_RUST_FRONTEND=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 PYTHONUNBUFFERED=1
    export HSA_NO_SCRATCH_RECLAIM=1 OMP_NUM_THREADS=4 VLLM_ROCM_MXFP8_AITER_HEURISTIC_SHAPES=2048x6144,576x6144,128x6144,2624x6144,2048x2048,4096x2048,6144x2048,512x6144,6144x256,4096x6144,3072x6144,6144x1536
    export VLLM_FUSED_GATEUP_SWIGLU_MXFP8=1 VLLM_ENABLE_MLP_SILU_MXFP8_FUSION=1 VLLM_ROCM_PARALLEL_INDEX_TOPK=1 VLLM_ROCM_USE_AITER_TRITON_ROPE=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1
    exec vllm serve "$WEIGHTS" --served-model-name glm54 --host "$BIND" --port "$PORT" \
      --seed 7 --language-model-only --enable-prefix-caching --attention-backend ROCM_AITER_MLA_SPARSE --kv-cache-dtype fp8 \
      --attention-config '{"indexer_kv_dtype":"fp8"}' \
      --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$K,\"use_local_argmax_reduction\":false,\"rejection_sample_method\":\"synthetic\",\"synthetic_acceptance_length\":$AL}" \
      --max-num-batched-tokens 16384 --long-prefill-token-threshold 8192 --gpu-memory-utilization 0.9 --stream-interval 10 --disable-uvicorn-access-log \
      --tensor-parallel-size 8 --max-num-seqs "$SLOTS" --max-cudagraph-capture-size "$((SLOTS*(K+1)))" --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}'
    ;;
  *) exit 2 ;;
esac
