# SPDX-License-Identifier: Apache-2.0
"""Read GLM_PULL lines from D logs. Only TP rank 0 reports, and only for batches entering the pull worker."""

import argparse
import collections
import json
import math
import re
from pathlib import Path

PATTERN = re.compile(
    r"GLM_PULL dp=(\d+) batch=(\d+) prompt=(\d+) local=(\d+) external=(\d+) tasks=(\d+) "
    r"width=(\d+) failed=(\d+) elapsed_ms=([0-9.]+) sources=([0-9.,-]+)"
)


def summarize(lines):
    groups = collections.defaultdict(list)
    for line in lines:
        match = PATTERN.search(line)
        if not match:
            continue
        dp, batch, prompt, local, external, tasks, width, failed = map(int, match.groups()[:8])
        row = (batch, prompt, local, external, tasks, failed, float(match[9]), match[10])
        groups[width, dp].append(row)
        groups[width, -1].append(row)
    if not groups:
        raise ValueError("No GLM_PULL observations. Check glm_pull_stats, INFO logging and remote KV traffic.")
    for (width, dp), rows in sorted(groups.items()):
        n, prompt, local, external, tasks, fail = [sum(col) for col in list(zip(*rows, strict=True))[:6]]
        times = sorted(r[6] for r in rows)
        sources = collections.Counter(s for r in rows for s in r[7].split(",") if s != "-")
        yield dict(
            width=width,
            dp="all" if dp == -1 else dp,
            pull_batches=len(rows),
            requests=n,
            failed=fail,
            local_pct_of_pulled_prompts=round(local * 100 / prompt, 2) if prompt else None,
            external_tokens_per_request=round(external / n, 1) if n else None,
            tasks=tasks,
            p50_batch_ms=times[math.ceil(len(times) * 0.5) - 1],
            p95_batch_ms=times[math.ceil(len(times) * 0.95) - 1],
            sources_seen=len(sources),
            busiest_pp_tp_by_tasks=sources.most_common(3),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()

    def lines():
        for path in args.logs:
            with path.open(encoding="utf8", errors="replace") as source:
                yield from source

    for row in summarize(lines()):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
