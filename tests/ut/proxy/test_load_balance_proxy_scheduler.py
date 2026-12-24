import asyncio

import pytest

from examples.disaggregated_prefill_v1 import load_balance_proxy_server_example as proxy


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("retry prefill failed"), asyncio.CancelledError()],
    ids=["prefill-error", "request-cancelled"],
)
def test_failed_reassignment_releases_previous_decoder_once(monkeypatch, failure):
    scheduler = proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 19001)],
        decoder_instances=[("127.0.0.1", 19002)],
    )
    runtime = proxy.WorkerRuntime(scheduler)
    monkeypatch.setattr(proxy, "runtime", runtime)

    prefiller_score = 100.0
    decoder_score = 1000.0
    prefiller = scheduler.begin_request(prefiller_score)
    decoder = scheduler.pick_decoder(decoder_score)
    previous_instance = proxy.InstanceInfo(
        request_id="request-0",
        prefiller_key=prefiller["key"],
        prefiller_score=prefiller_score,
        decoder_key=decoder["key"],
        decoder_score=decoder_score,
        decoder_host=decoder["host"],
        decoder_port=decoder["port"],
    )

    async def fail_assignment(*args, **kwargs):
        raise failure

    monkeypatch.setattr(proxy, "assign_instances", fail_assignment)

    async def run_reassignment_and_cleanup():
        with pytest.raises(type(failure)):
            await proxy.reassign_instances(
                "/v1/chat/completions",
                {},
                128,
                previous_instance,
                previous_prefiller_kv_released=True,
            )
        await proxy._finish_instance(runtime, previous_instance, release_prefill_kv=False)

    asyncio.run(run_reassignment_and_cleanup())

    decoder_state = scheduler.decoders[decoder["key"]]
    assert decoder_state.active_tokens == 0.0
    assert scheduler.request_num == 0


def test_glm_hint_ignores_tail_and_never_overrides_load():
    meta = {"remote_num_prompt_tokens": 131072, "remote_block_ids": [list(range(1024))]}
    hint = proxy.glm_prefix_hint("p", meta)
    assert hint is not None
    meta["remote_block_ids"][0][-1] = 1100
    assert proxy.glm_prefix_hint("p", meta) == hint
    meta["remote_block_ids"][0][500] = 1111
    assert proxy.glm_prefix_hint("p", meta) != hint
    assert proxy.glm_prefix_hint("p", {}) is None
    assert proxy.glm_prefix_hint("other", meta) != proxy.glm_prefix_hint("p", meta)
    scheduler = proxy.SharedProxyScheduler([("127.0.0.1", 19001)], [("127.0.0.1", 19002 + i) for i in range(16)])
    p = scheduler.begin_request(5)
    warm = list(scheduler.decoders)[10]
    scheduler.release_prefill_kv(p["key"], 5, warm, hint)
    selected = [scheduler.pick_decoder(131072, hint)["key"] for _ in range(32)]
    assert selected[0] == warm and len(set(selected[:16])) == 16
    assert all(selected.count(k) == 2 for k in scheduler.decoders)
    for key in selected:
        scheduler.release_decoder(key, 131072)
    scheduler._pool(proxy.ServerRole.DECODE).tainted.add(warm)
    assert scheduler.pick_decoder(131072, hint)["key"] != warm


def test_glm_hint_bound_and_disabled():
    scheduler = proxy.SharedProxyScheduler([("127.0.0.1", 19001)], [("127.0.0.1", 19002), ("127.0.0.1", 19003)])
    first, second = scheduler.decoders
    for i in range(10):
        p = scheduler.reserve_prefill_kv(1)
        scheduler.release_prefill_kv(p["key"], 1, second, bytes([i]))
    assert len(scheduler.decoders[second].recent_prefixes) == 4
    assert scheduler.pick_decoder(1)["key"] == first


def test_glm_token_load_uses_producer_count(monkeypatch):
    from types import SimpleNamespace

    scheduler = proxy.SharedProxyScheduler([("127.0.0.1", 19001)], [("127.0.0.1", 19002)])
    args = SimpleNamespace(glm_token_load=True, glm_prefix_affinity=True, max_retries=1, retry_delay=0.001)
    monkeypatch.setattr(proxy, "get_global_args", lambda: args)
    meta = {"remote_num_prompt_tokens": 131072, "remote_block_ids": [list(range(1024))]}

    async def send(*a, **kw):
        return SimpleNamespace(json=lambda: {"kv_transfer_params": meta})

    async def schedule(name, *a, **kw):
        return getattr(scheduler, name)(*a, **kw)

    async def client(*a):
        return SimpleNamespace(base_url="http://localhost")

    runtime = SimpleNamespace(schedule=schedule, get_client=client)
    monkeypatch.setattr(proxy, "send_request_to_service", send)
    monkeypatch.setattr(proxy, "runtime", runtime)
    info = asyncio.run(proxy.assign_instances("/v1/completions", {"request_id": "r"}, 999999, is_initial_request=True))
    assert info.decoder_score == 131072 and info.prefix_hint is not None
    assert scheduler.decoders[info.decoder_key].active_tokens == 131072
    asyncio.run(proxy._finish_instance(runtime, info, release_prefill_kv=True))
    assert scheduler.decoders[info.decoder_key].active_tokens == 0
