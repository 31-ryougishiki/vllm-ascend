#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run against the PD proxy, one warm server configuration per invocation.
set -euo pipefail
url=${1:?Usage: bash bench.sh PROXY_URL CONCURRENCY NUM_PROMPTS SEED RESULT_DIR [TOKENIZER]}
concurrency=${2:?missing concurrency}
count=${3:?missing prompt count}
seed=${4:?use a different seed on each run against the same live cache}
results=${5:?missing result directory}
tokenizer=${6:-/mm_data/model/GLM-5.3-w8a8c8/}
mkdir -p "$results"
name="c${concurrency}-n${count}-s${seed}-$(date +%Y%m%dT%H%M%S).json"
vllm bench serve --backend vllm --base-url "${url%/}" --endpoint /v1/completions \
    --model glm5 --tokenizer "$tokenizer" --trust-remote-code \
    --dataset-name random --random-range-ratio 0 \
    --random-prefix-len 117965 --random-input-len 13107 --random-output-len 1024 \
    --ignore-eos --seed "$seed" --num-warmups 1 --num-prompts "$count" \
    --max-concurrency "$concurrency" --request-rate inf \
    --percentile-metrics ttft,tpot,itl --metric-percentiles 50,95,99 \
    --goodput ttft:10000 tpot:20 --save-result --save-detailed \
    --result-dir "$results" --result-filename "$name"
python3 "$(dirname "$0")/score.py" "$results/$name"
