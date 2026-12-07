"""Host-clock KV timings. Set VLLM_ASCEND_KV_STAGE_TIMING=1 to emit them at INFO."""

import json
import logging
import os
import queue
import threading
import time

LOGGER = logging.getLogger("vllm.kv_stages")
LEVEL = logging.INFO if os.environ.get("VLLM_ASCEND_KV_STAGE_TIMING") == "1" else logging.DEBUG


def start():
    return time.perf_counter_ns() if LOGGER.isEnabledFor(LEVEL) else None


def finish(begin, stage, *, end=None, **fields):
    if begin is None:
        return
    if end is None:
        end = time.perf_counter_ns()
    LOGGER.log(
        LEVEL,
        "KV_STAGE %s",
        json.dumps(
            dict(
                stage=stage,
                pid=os.getpid(),
                tid=threading.get_native_id(),
                start_ns=begin,
                duration_ns=end - begin,
                **fields,
            )
        ),
    )


def request_call(request_id, stage, method, *args, **kwargs):
    begin = start()
    if begin is None:
        return method(*args, **kwargs)
    try:
        result = method(*args, **kwargs)
    except Exception:
        finish(begin, stage, request_id=request_id, status="exception")
        raise
    finish(begin, stage, request_id=request_id)
    return result


def memcache_batch(stage, method, keys, addresses, sizes, direction):
    """Measure the native synchronous API. Size and status accounting follow the end timestamp."""
    begin = start()
    if begin is None:
        return method(keys, addresses, sizes, direction.value)
    try:
        result = method(keys, addresses, sizes, direction.value)
    except Exception:
        finish(begin, stage, direction=direction.name, keys=len(keys), status="exception")
        raise
    end = time.perf_counter_ns()
    finish(
        begin,
        stage,
        end=end,
        direction=direction.name,
        keys=len(keys),
        bytes=sum(map(sum, sizes)),
        failed=None if result is None else sum(code != 0 for code in result),
    )
    return result


class TimedTransferQueue(queue.Queue):
    """Preserve normal queue values, including shutdown sentinels and failed-job drains."""

    def _put(self, item):
        super()._put((time.perf_counter_ns(), item))

    def get(self, *args, **kwargs):
        begin, item = super().get(*args, **kwargs)
        if getattr(item, "req_id", None) is not None:
            finish(begin, "pool.queue", request_id=getattr(item, "req_id", None))
        return item
