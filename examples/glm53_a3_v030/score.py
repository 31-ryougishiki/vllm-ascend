# SPDX-License-Identifier: Apache-2.0
"""Score exact-length requests from vLLM 0.30 bench serve --save-detailed JSON."""

import json
import math
import sys
from pathlib import Path


def score(data):
    target = 131072, 1024
    duration = data["duration"]
    if duration <= 0:
        raise ValueError("Invalid benchmark duration")
    rows = list(zip(data["input_lens"], data["output_lens"], data["ttfts"], data["latencies"], strict=True))
    if not rows or len(rows) != data["completed"] + data["failed"]:
        raise ValueError("Missing requests in benchmark data")
    ttft_miss = tpot_miss = good = invalid = 0
    for inputs, outputs, first, latency in rows:
        if (inputs, outputs) != target or not 0 < first <= latency or not math.isfinite(latency):
            invalid += 1
            continue
        tpot = (latency - first) / (outputs - 1)
        ttft_miss += first > 10
        tpot_miss += tpot > 0.020
        good += first <= 10 and tpot <= 0.020
    return dict(
        total=len(rows),
        failed=data["failed"],
        invalid_or_wrong_length=invalid,
        ttft_misses=ttft_miss,
        tpot_misses=tpot_miss,
        joint_pass=good,
        pass_pct=round(100 * good / len(rows), 3),
        goodput_rps=round(good / duration, 4),
    )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, json.dumps(score(json.loads(Path(path).read_text(encoding="utf-8")))))
