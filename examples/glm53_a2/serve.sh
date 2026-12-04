#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || ! -f "$1/config.json" ]]; then
    echo "Usage: bash serve.sh /path/to/reduced-checkpoint [vllm serve options...]" >&2
    exit 2
fi
model_path=$1
shift

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

exec vllm serve "$model_path" \
    --served-model-name glm53-reduced \
    --host 127.0.0.1 --port 8000 \
    --distributed-executor-backend mp \
    --tensor-parallel-size 8 --data-parallel-size 1 \
    --enable-expert-parallel --enforce-eager \
    --quantization ascend --trust-remote-code \
    --max-model-len 4096 --max-num-batched-tokens 2048 --max-num-seqs 4 \
    --gpu-memory-utilization 0.85 \
    "$@"
