# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay the A2 TND C8 prefill profile with a synthetic, non-contiguous physical page map."""

import argparse
import json
import math
import statistics

import torch


def make_case(device, dtype, case, seed, scale):
    rng = torch.Generator().manual_seed(seed)
    width, page_size, topk = 1563, 128, 2048
    query_ends = (512, 1024)
    kv_lengths = (200000, 199971)
    num_pages = 62734 if case == "profile" else 2 * width
    query = torch.randn(1024, 64, 576, generator=rng).to(dtype)
    table = torch.randperm(num_pages, generator=rng)[: 2 * width].reshape(2, width)
    cache = torch.empty(num_pages, page_size, 1, 656, device=device, dtype=torch.int8)
    # Initialize precisely the pages reachable through the table. Limit host
    # and device temporaries to 32 pages, including for the 5.27 GB cache.
    for ids in table.flatten().split(32):
        shape = (ids.numel(), page_size, 1)
        nope = torch.randint(-8, 9, (*shape, 512), dtype=torch.int8, generator=rng)
        rope = torch.randn(*shape, 64, generator=rng).to(dtype)
        scales = 0.125 + 0.625 * torch.rand(*shape, 4, generator=rng)
        packed = torch.cat((nope, rope.view(torch.int8), scales.view(torch.int8)), dim=-1)
        cache.index_copy_(0, ids.to(device), packed.to(device))
    indices = torch.empty(1024, 1, topk, dtype=torch.int32)
    for b, end in enumerate(query_ends):
        start = query_ends[b - 1] if b else 0
        for t in range(start, end):
            visible = kv_lengths[b] - (end - t) + 1
            indices[t, 0] = torch.randperm(visible, generator=rng, dtype=torch.int32)[:topk]
    if case == "tail":
        # Cover scalar fallback (<128), a non-vector tail, and one partial S2 tile.
        for t, count in ((0, 127), (511, 257), (512, 511), (1023, 1025)):
            indices[t, 0, count:] = -1
    return dict(
        query=query.to(device),
        key=cache,
        value=cache,
        sparse_indices=indices.to(device),
        block_table=table.to(device=device, dtype=torch.int32),
        actual_seq_lengths_query=torch.tensor(query_ends, device=device, dtype=torch.int32),
        actual_seq_lengths_kv=torch.tensor(kv_lengths, device=device, dtype=torch.int32),
        scale_value=scale,
        key_quant_mode=2,
        value_quant_mode=2,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
    )


def reference_rows(inputs, rows):
    """Independently unpack only the referenced rows and compute attention on CPU."""
    query = inputs["query"]
    table = inputs["block_table"].cpu().long()
    ends = inputs["actual_seq_lengths_query"].cpu().tolist()
    lengths = inputs["actual_seq_lengths_kv"].cpu().tolist()
    cache = inputs["key"].view(-1, 656)
    result = []
    for t in rows:
        batch = next(b for b, end in enumerate(ends) if t < end)
        idx = inputs["sparse_indices"][t, 0].cpu().long()
        visible = lengths[batch] - (ends[batch] - t) + 1
        idx = idx[(idx >= 0) & (idx < visible)]
        physical = table[batch, idx // 128] * 128 + idx % 128
        packed = cache.index_select(0, physical.to(cache.device)).cpu()
        scales = packed[:, 640:].contiguous().view(torch.float32)
        nope = (packed[:, :512].float() * scales.repeat_interleave(128, dim=-1)).to(query.dtype).float()
        rope = packed[:, 512:640].contiguous().view(query.dtype).float()
        logits = query[t].cpu().float() @ torch.cat((nope, rope), dim=-1).T
        result.append((logits * inputs["scale_value"]).softmax(-1) @ nope)
    return torch.stack(result)


def check(label, actual, expected, atol, rtol):
    if actual.shape != expected.shape:
        raise AssertionError(f"{label}: {actual.shape} != {expected.shape}")
    failures, max_error = 0, 0.0
    for a, e in zip(actual.split(16), expected.split(16)):
        a, e = a.float(), e.float()
        error = (a - e).abs()
        good = torch.isfinite(a) & torch.isfinite(e) & (error <= atol + rtol * e.abs())
        failures += (~good).sum().item()
        max_error = max(max_error, error.nan_to_num(nan=math.inf).max().item())
    print(json.dumps(dict(check=label, max_abs_error=max_error, failures=failures, atol=atol, rtol=rtol)), flush=True)
    if failures:
        raise AssertionError(f"{label}: {failures} values exceed tolerance")


@torch.inference_mode()
def main(args):
    import torch_npu

    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.utils import enable_custom_op

    if get_ascend_device_type() != AscendDeviceType.A2:
        raise RuntimeError("Use an A2 build on an Atlas A2 NPU")
    torch.npu.set_device(0)
    calls = {}
    if args.impl in ("both", "cann"):
        calls["cann"] = torch_npu.npu_kv_quant_sparse_flash_attention
    if args.impl in ("both", "candidate"):
        if not enable_custom_op():
            raise RuntimeError("Build and enable the vLLM Ascend custom ops")
        calls["candidate"] = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm
    dtype = getattr(torch, args.dtype)
    inputs = make_case("npu:0", dtype, args.case, args.seed, args.scale)
    print(json.dumps(dict(device=torch.npu.get_device_name(0), **vars(args))), flush=True)
    rows = [0, 511, 512, 1023]
    expected = reference_rows(inputs, rows)
    # BF16 uses the upstream QSFA random-data tolerance. FP16 thresholds are
    # for this synthetic random-input comparison (absolute + relative).
    atol, rtol = (0.06, 0.0078125) if dtype == torch.bfloat16 else (0.01, 0.005)
    outputs = {}
    for name, call in calls.items():
        out = call(**inputs)
        out = out[0] if isinstance(out, tuple) else out
        if out.shape != (1024, 64, 512) or out.dtype != dtype:
            raise AssertionError(f"{name}: unexpected {out.shape}, {out.dtype}")
        outputs[name] = out.cpu()
        check(f"{name}/fp32", outputs[name][rows], expected, atol, rtol)
    if len(outputs) == 2:
        check("candidate/cann", outputs["candidate"], outputs["cann"], atol, rtol)

    names = list(calls)
    samples = {name: [] for name in names}
    for _ in range(args.warmup):
        for call in calls.values():
            call(**inputs)
    torch.npu.synchronize()
    for i in range(args.iters):
        for name in names if i % 2 == 0 else reversed(names):
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
            calls[name](**inputs)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
    for name, times in samples.items():
        print(
            json.dumps(
                dict(
                    impl=name,
                    p50_ms=statistics.median(times),
                    p95_ms=sorted(times)[math.ceil(0.95 * len(times)) - 1],
                    samples_ms=times,
                )
            )
        )
    if len(samples) == 2:
        print(
            json.dumps(dict(speedup_p50=statistics.median(samples["cann"]) / statistics.median(samples["candidate"])))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("profile", "compact", "tail"), default="profile")
    parser.add_argument("--impl", choices=("both", "cann", "candidate"), default="both")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--scale", type=float, default=576**-0.5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 0 or args.iters < 1:
        parser.error("warmup must be nonnegative and iters must be positive")
    main(args)
