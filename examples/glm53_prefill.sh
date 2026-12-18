#!/usr/bin/env bash
# GLM-5.3 W8A8C8 prefill benchmark. Run inside the Ascend serving container.
set -euo pipefail

model=${1:?Usage: bash glm53_prefill.sh MODEL_DIR [auto|41|38|36] [PORT]}
mode=${2:-auto}
port=${3:-8000}
case "$mode" in
    auto) depths=(41 38 36) ;;
    41|38|36) depths=("$mode") ;;
    *) echo "Expected auto, 41, 38 or 36" >&2; exit 2 ;;
esac

# Refuse to start an unmodified installation or a different architecture.
python - "$model" <<'PY'
import json
import sys
from pathlib import Path

from vllm_ascend.models import glm53_41

config = json.loads((Path(sys.argv[1]) / "config.json").read_text())
if config.get("model_type") != "glm_moe_dsa" or config.get("num_hidden_layers") != 78:
    raise SystemExit("Expected a full 78-layer GLM-5.3 checkpoint.")
print("Using", glm53_41.__file__)
PY

unset VLLM_PP_LAYER_PARTITION
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_KV_CACHE_LAYOUT=HND
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=512
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
if [[ -n "${LOCAL_IP:-}" ]]; then
    export VLLM_HOST_IP="$LOCAL_IP" HCCL_IF_IP="$LOCAL_IP"
fi
if [[ -n "${NIC_NAME:-}" ]]; then
    export GLOO_SOCKET_IFNAME="$NIC_NAME" TP_SOCKET_IFNAME="$NIC_NAME" HCCL_SOCKET_IFNAME="$NIC_NAME"
fi

log_dir=$(mktemp -d "${TMPDIR:-/tmp}/glm53-prefill.XXXXXXXX")
for depth in "${depths[@]}"; do
    log="$log_dir/$depth.log"
    echo "GLM-5.3 prefill, $depth layers, PP1 PCP16, no MTP. Log: $log"
    if vllm serve "$model" \
        --hf-overrides "{\"num_hidden_layers\":$depth,\"num_nextn_predict_layers\":0}" \
        --served-model-name glm5 --port "$port" --seed 1024 \
        --pipeline-parallel-size 1 --tensor-parallel-size 1 --prefill-context-parallel-size 16 \
        --distributed-executor-backend mp --enable-expert-parallel --enable-eplb \
        --eplb-config '{"num_redundant_experts":32,"window_size":200,"step_interval":200,"use_async":true,"policy":"stair"}' \
        --enable-chunked-prefill --enable-prefix-caching --async-scheduling \
        --max-model-len 135000 --max-num-seqs 64 --max-num-batched-tokens 16384 \
        --gpu-memory-utilization 0.88 --quantization ascend --kv-cache-dtype int8 \
        --attention_config.indexer_kv_dtype int8 --safetensors-load-strategy prefetch \
        --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
        --additional-config '{"enable_fused_mc2":3,"enable_flashcomm1":true,"enable_shared_expert_dp":true,"eplb_config":{"load_collection_phase":"prefill"}}' \
        2>&1 | tee "$log"; then
        exit 0
    else
        status=${PIPESTATUS[0]}
    fi
    # Never switch models after startup or mask unrelated failures.
    if [[ "$mode" != auto || "$depth" == 36 || "$status" -ge 128 ]] ||
        grep -qi 'Application startup complete' "$log" ||
        ! grep -Eqi '(NPU|ACL|device).*out of memory|no available memory for the cache blocks|KV cache.*(larger than|exceeds).*available' "$log"; then
        exit "$status"
    fi
    echo "Device or KV memory exhausted during startup. Retrying with fewer layers." >&2
done
