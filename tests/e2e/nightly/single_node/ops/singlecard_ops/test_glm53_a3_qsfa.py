# SPDX-License-Identifier: Apache-2.0
"""A3 smoke test and microbenchmark. Can also be run directly without pytest."""

import statistics

import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op


def _time_us(call):
    for _ in range(5):
        call()
    torch.npu.synchronize()
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(25)]
    for start, end in events:
        start.record()
        call()
        end.record()
    torch.npu.synchronize()
    return 1000 * statistics.median(start.elapsed_time(end) for start, end in events)


@torch.inference_mode()
def _check(batch, rows, heads, capture):
    # 1024 physical pages per request, padded logical width for max_model_len=200000.
    torch.manual_seed(1024)
    pages = 1024 * batch
    shape = (pages, 128, 1)
    latent = torch.randint(-32, 33, (*shape, 512), dtype=torch.int8)
    rope = torch.randn(*shape, 64, dtype=torch.bfloat16).view(torch.int8)
    scales = torch.full((*shape, 4), 0.03125, dtype=torch.float32).view(torch.int8)
    kv = torch.cat((latent, rope, scales), dim=-1).npu()
    table = torch.zeros(batch, 1563, dtype=torch.int32)
    table[:, :1024] = torch.randperm(pages, dtype=torch.int32).reshape(batch, -1)
    # Use non-repeating scattered candidates, all valid even for the first query.
    starts = torch.randint(0, 120000, (rows * batch, 1, 1), dtype=torch.int32)
    indices = ((starts + torch.arange(2048, dtype=torch.int32) * 7919) % (131072 - rows)).npu()
    query = torch.randn(batch * rows, heads, 576, dtype=torch.bfloat16).npu()
    inputs = dict(
        query=query,
        key=kv,
        value=kv,
        sparse_indices=indices,
        scale_value=192**-0.5,
        block_table=table.npu(),
        actual_seq_lengths_query=(torch.arange(1, batch + 1, dtype=torch.int32) * rows).npu(),
        actual_seq_lengths_kv=torch.full((batch,), 131072, dtype=torch.int32).npu(),
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        sparse_block_size=1,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        key_quant_mode=2,
        value_quant_mode=2,
        rope_head_dim=64,
    )

    def builtin():
        result = torch_npu.npu_kv_quant_sparse_flash_attention(**inputs)
        return result[0] if isinstance(result, tuple) else result

    def custom():
        return torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(**inputs, return_softmax_lse=False)[0]

    def check(out):
        ref = builtin()
        assert out.shape == ref.shape and out.dtype == ref.dtype
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out.float(), ref.float(), atol=0.01, rtol=0.01)

    check(custom())
    print(f"{batch=} {rows=} {heads=} eager p50 us: builtin={_time_us(builtin):.1f} custom={_time_us(custom):.1f}")
    if capture:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
            replay_out = custom()
        for _ in range(2):
            # Keep storage fixed and invalidate any stale data from capture.
            query.mul_(-0.75)
            inputs["block_table"].copy_(inputs["block_table"].roll(1, 0))
            kv[..., :512].neg_()
            graph.replay()
            torch.npu.synchronize()
            check(replay_out)


def test_glm53_a3_qsfa():
    if get_ascend_device_type() != AscendDeviceType.A3:
        import pytest

        pytest.skip("Atlas A3 only")
    assert enable_custom_op()
    for batch, rows, heads, capture in ((1, 824, 64, False), (1, 6, 32, True), (4, 4, 32, True), (4, 6, 32, True)):
        _check(batch, rows, heads, capture)


if __name__ == "__main__":
    assert get_ascend_device_type() == AscendDeviceType.A3
    test_glm53_a3_qsfa()
    print("A3 GLM QSFA checks passed")
