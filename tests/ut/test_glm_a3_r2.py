# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the opt-in GLM A3 hot paths."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import indexer
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADSACPImpl
from vllm_ascend.spec_decode import llm_base_proposer as proposer
from vllm_ascend.weight_switch.o_proj import OProjWeightSwitchMixin


@pytest.mark.parametrize("cache", [True, False])
def test_glm_private_pool(monkeypatch, cache):
    layer = object.__new__(AscendSFADSACPImpl)
    layer._glm_cache_o_proj = cache
    method = Mock()
    layer._get_o_proj_weight_switch_method = lambda: method
    layer._get_o_proj_weight_switch_state = lambda: NS()
    gather = Mock()
    monkeypatch.setattr(OProjWeightSwitchMixin, "_all_gather_o_proj_full_weight", gather)
    layer._all_gather_o_proj_full_weight()
    layer._all_gather_o_proj_full_weight()
    assert gather.call_count == (1 if cache else 2)
    assert method.wait_weight_all_gather.call_count == int(cache)


def test_glm_stride():
    vc = NS(
        model_config=NS(hf_config=NS(model_type="glm_moe_dsa"), enforce_eager=True, enable_sleep_mode=False),
        kv_transfer_config=NS(kv_role="kv_producer"),
        lora_config=None,
    )
    layer = NS(
        vllm_config=vc,
        layer_name="model.layers.44.self_attn.attn",
        tp_size=16,
        enable_dsa_cp_full_o_proj=True,
        _is_mtp_layer=False,
        rl_weight_update_enabled=False,
    )
    check = AscendSFADSACPImpl._can_cache_glm_o_proj
    assert check(layer, 4) and not check(layer, 3) and not check(layer, 0)
    layer.rl_weight_update_enabled = True
    assert not check(layer, 1)
    layer.rl_weight_update_enabled = False
    vc.model_config.enable_sleep_mode = True
    assert not check(layer, 1)


@pytest.mark.parametrize("compute,overlap", [(True, True), (True, False), (False, True)])
def test_glm_indexer_order(monkeypatch, compute, overlap):
    events = []
    x = torch.ones(1, 2)

    def gather(t, group, async_op):
        events.append("issue")
        return t, NS(wait=lambda: events.append("wait"))

    monkeypatch.setattr(indexer, "get_tp_group", lambda: None)
    monkeypatch.setattr(indexer, "all_gather_async", gather)
    monkeypatch.setattr(indexer, "HAS_TRITON", True)
    monkeypatch.setattr(indexer, "rope_forward_triton_siso", lambda t, *a, **kw: t, raising=False)
    meta = NS(
        cos=x,
        sin=x,
        slot_mapping=x,
        actual_seq_lengths_query=x,
        actual_seq_lengths_key=x,
        topk_selector=lambda *a: events.append("topk"),
    )
    layer = NS(
        _pcp_active=False,
        _dsa_cp_active=True,
        enable_sparse_li_quant=True,
        _glm_index_overlap=overlap,
        forward_k=lambda *a: (x, x, x),
        write_cache=lambda *a: events.append("write"),
        wk_weights_proj=True,
        wq_b=lambda q: (q, None),
        n_head=1,
        head_dim=2,
        qk_rope_head_dim=2,
        is_rope_neox_style=False,
        _quantize_li_tensor=lambda t: (t, events.append("query")),
    )
    cls = indexer.AscendSFAIndexerBackend
    layer._gather_cache_inputs = cls._gather_cache_inputs.__get__(layer)
    cls.forward(layer, x, x, x, meta, compute, NS(wait=lambda: events.append("attn")))
    expected = ["attn", "issue", "issue"]
    if compute and overlap:
        expected.append("query")
    expected += ["wait", "wait", "write"]
    if compute:
        if not overlap:
            expected.append("query")
        expected.append("topk")
    assert events == expected


@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("pair", [True, False])
def test_glm_draft_loop(monkeypatch, k, pair):
    monkeypatch.setattr(proposer, "lmhead_tp_enable", lambda: False)
    monkeypatch.setattr(proposer, "get_forward_context", NS)
    monkeypatch.setattr(proposer, "_EXTRA_CTX", NS())

    class Draft:
        def __call__(self, input_ids, positions, hidden_states, **kw):
            traces.append((input_ids.clone(), positions.clone(), hidden_states.clone()))
            t = hidden_states + input_ids[:, None] + positions[:, None]
            return (t, t + 1) if pair else t

        def compute_logits(self, t):
            return torch.cat([t, -t], dim=-1)

        def glm_draft_top1(self, t):
            return self.compute_logits(t).argmax(-1)

    traces = []

    def run(fast, top1):
        traces.clear()
        p = NS(
            _glm_mtp_loop=fast,
            _glm_mtp_top1=top1,
            model=Draft(),
            _share_mtp_indices=False,
            method="mtp",
            runner=None,
            num_speculative_tokens=k,
            parallel_drafting=False,
            uses_mrope=False,
            use_cuda_graph=False,
            pass_hidden_states_to_model=True,
            device="cpu",
            input_ids=torch.arange(6, dtype=torch.int32),
            positions=torch.tensor([0, 1, 2, 3, 8, 9]),
            hidden_states=torch.arange(18).view(6, 3).float() - 15,
            arange=torch.arange(12, dtype=torch.int32),
            supports_mm_inputs=False,
            use_compress=False,
            vllm_config=NS(model_config=NS(max_model_len=10)),
            _sample_draft_from_logits=lambda logits, meta: (logits.argmax(-1), None),
        )
        p._set_positions = lambda n, x: p.positions[:n].copy_(x)
        p._get_positions = lambda n: p.positions[:n]
        out = proposer.AscendSpecDecodeBaseProposer._run_merged_draft(
            p, 6, 3, torch.tensor([5, 0, 4]), None, None, None, 6
        )
        return out, list(traces)

    ref = run(False, False)
    for fast, top1 in [(True, False), (False, True), (True, True)]:
        torch.testing.assert_close(run(fast, top1), ref, rtol=0, atol=0)


def test_glm_top1(monkeypatch):
    from vllm.model_executor.layers import logits_processor as lp

    from vllm_ascend.models.deepseek_mtp import AscendDeepSeekMTP
    from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode

    # Rank 1 has a padded final token. Tie on row 0 must prefer rank 0.
    local = torch.tensor([[1.0, 6.0, 3.0, 2.0], [2.0, 1.0, 2.0, 1.0]])
    remote = torch.tensor([[6.0, 1.0, 2.0, 30.0], [3.0, 8.0, 1.0, 30.0]])
    pairs = []

    def gather(pair, dim):
        pairs.append(pair)
        return torch.cat(pairs if len(pairs) == 2 else [pair, pair], dim=dim)

    monkeypatch.setattr(lp, "tensor_model_parallel_all_gather", gather)
    processor = NS(scale=1.0, soft_cap=None, _apply_head=lambda head, t, bias: t.clone())
    processor.get_top_tokens = lp.LogitsProcessor.get_top_tokens.__get__(processor)

    class Shared:
        def __call__(self, states):
            return states

    shared = Shared()
    wrapper = NS(model=NS(mtp_start_layer_idx=78, layers={"78": NS(shared_head=shared)}, logits_processor=processor))
    for rank, logits in enumerate([local, remote]):
        shared.head = NS(
            parallel_mode=VocabParallelMode.STANDARD,
            tp_size=2,
            shard_indices=NS(num_org_vocab_padding=rank, org_vocab_start_index=rank * 4),
        )
        ids = AscendDeepSeekMTP.glm_draft_top1(wrapper, logits)
    assert ids.tolist() == [1, 5]
    assert pairs[0].shape == (2, 2)
