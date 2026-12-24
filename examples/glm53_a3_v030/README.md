# GLM-5.3 W8A8C8 on A3 with v0.30.0

This experimental branch keeps vLLM v0.30.0 and starts from vLLM Ascend
[`c09d3e20b`](https://github.com/vllm-project/vllm-ascend/tree/c09d3e20b9c45c80b34ae3781440d90904a44023).
Use the [release recipe](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.2.html)
for the 200000-token four-node PP2 deployment. Keep P at TP16 PP2 with 42,36,
DSA-CP, eager and MTP1. Keep D at DP16 TP2 and FULL_DECODE_ONLY. Both use MRv1.

* MooncakeConnectorV2 pulls automatically reuse per-request offsets across layers
  of a whole-block spec. The cache lives for one address-building call. The transfer
  engine, byte ranges, padding rules, KV format and wire protocol stay unchanged.
* `additional_config.enable_glm_int8_qsfa` defaults to false. True opts compatible A3
  glm_moe_dsa layers into the custom packed INT8 operator. Separate P and D trials
  are essential. The routing adapts [#24711](https://github.com/vllm-project/vllm-ascend/pull/24711).
  The arch22 kernel source comes from [732f0dfa2](https://github.com/vllm-project/vllm-ascend/commit/732f0dfa21f8b4993eef7c1974db0b7bd6a09338)
  including candidate trimming and KV preparation. The latter requires a block
  table at most 256 pages wide. A 128 Ki context with 128-token pages exceeds
  that bound. Do not extrapolate short-context results. A3 compilation, output
  quality, graph replay and service speed on CANN 9.2.1 require on-device checks.

## Prepare a separate package in each container

Use a clean `quay.io/ascend/vllm-ascend:v0.30.0-a3` container and a fresh
checkout. Do not overwrite /vllm-workspace/vllm-ascend. The setup checks the
installed Python files against the tag and copies the image extension and libraries.
The torch schema and ACLNN entry point are unchanged. No pip upgrades are needed.

```bash
git clone --branch perf/glm53-a3-v030-128k --single-branch \
  https://github.com/31-ryougishiki/vllm-ascend.git /opt/glm030-src
cd /opt/glm030-src
bash examples/glm53_a3_v030/prepare.sh stock /opt/glm030-stock
# Optional second build in the same clean shell, before activating anything.
bash examples/glm53_a3_v030/prepare.sh rebuild /opt/glm030-new
```

Stock reuses the v0.30.0 vendor operators. Rebuild compiles the complete A3
vendor set including the updated QSFA with the tag's `csrc/build_aclnn.sh`.
It needs the image toolkit, build dependencies and the pinned CATLASS submodule
(`git submodule update --init csrc/third_party/catlass`, can be staged offline).
Use a fresh directory per attempt. Never mix the host tiling library and device
kernel from different builds. Keep each node on the same commit and architecture.
Check the exit status before activating. A failed rebuild leaves the stock package intact.

## Validate, launch and roll back

Start outside both source trees. Run on a free A3 device before serving.
The smoke test compares custom outputs to torch_npu, times eager calls and
checks graph replay after changing input data. Run it for each package used for QSFA.

```bash
cd /tmp
source /opt/glm030-new/activate.sh
python3 -c 'import vllm_ascend as a; print(a.__file__)'
t=/opt/glm030-src/tests/e2e/nightly/single_node/ops/singlecard_ops
ASCEND_RT_VISIBLE_DEVICES=0 python3 "$t/test_glm53_a3_qsfa.py"
```

Source the matching activate.sh after any existing path exports and before
`vllm serve` in each launch script. For the stock variant use /opt/glm030-stock.
To opt in, add `"enable_glm_int8_qsfa": true` to the existing additional-config
object on both P nodes or all D ranks. Verify the eligibility log and look for
`KvQuantSparseFlashAttentionVllm` in a short trace. Missing custom-op registration
keeps the built-in path. Kernel errors require a restart. Disable this key to
retain only the pull optimization. To restore the original image, remove the
key and activation line, then restart from a clean shell outside the checkout.

## Evaluate through a streaming OpenAI completions proxy

```bash
bash /opt/glm030-src/examples/glm53_a3_v030/bench.sh \
  "$PROXY_URL" 16 160 1024 /tmp/glm030-results
```

Arguments are proxy base URL, concurrency, request count, seed, result directory,
then optional local tokenizer path. A synthetic common prefix of 117965 tokens
and 13107 unique tokens targets 90% reuse. Warmup reuses the first prompt.
Measure the actual P token hit ratio and D local hits separately. Change seeds
between runs against the same live cache. Use the same seed schedule across builds.
Use real workloads for MTP selection. The score script checks 131072 inputs and
1024 outputs per request and counts simultaneous TTFT <= 10 s and TPOT <= 20 ms
passes per benchmark second. Keep failures in the denominator. Report percentiles,
actual hits, per-rank KV pressure, preemptions and correctness alongside goodput.

## Second round on the existing A3 runtime

Keep the original QSFA choice and all serving settings for the control.
These options are independent entries in the existing additional-config JSON.
They default to off and need no further C++ or operator changes after 92b90a06b.

| Side | Option | First trial | What to check |
| --- | --- | --- | --- |
| D | enable_glm_mtp_top1 | true | Standard TP2 vocabulary shards, greedy eager MTP only. Check TP gather payload, draft acceptance and TPOT. |
| D | enable_glm_mtp_loop | true | Compare IDs, position boundaries and draft time. Keeps padded model input size unchanged. |
| P | enable_glm_index_overlap | true | Eager DSA-CP. Compare indexer waits and TTFT with identical cache hits. |
| P | glm_o_proj_cache_stride | 4 | Static eager producer. Cache layers 0, 4, 8, ... and check remaining KV blocks before trying 2 or 1. Use 0 to disable. |

Keep flags identical on every worker in the same role. Do not use the O projection
cache for dynamic weights, adapters, sleep mode or in-place reloads. Restart the
process after changing weights. For 131072 input, 1024 output and 90% token prefix
reuse, compare warm runs at the same arrival rate. Count requests meeting both
TTFT <= 10 s and TPOT <= 20 ms. Track P and D cache hit tokens separately.

## Third round on MooncakeConnectorV2 pull and the example proxy

On D, add `"glm_pull_replicas": 1, "glm_pull_stats": true` inside
`kv_transfer_config.kv_connector_extra_config`. Use identical settings on all
decoder ranks. Zero retains the original mapping. One offsets the source by
global DP rank and local TP rank. Two or four also divide each PP stage's layer
pairs across that many equivalent sources per request. The path applies only
to full 16-way MLA replica groups on GLM DSA, P TP16 PP2 to D TP2 DP16,
without KVPP, PCP or DCP sharding. It does not change source block IDs, payload
format or total bytes. Extra sessions can increase overhead. Start with one.

Run `python3 pull_stats.py D*.log` over one steady-state interval. Only TP0
logs the receiving thread's batch elapsed time, including the slowest task.
Local and external token counts cover pulls only. Fully local hits are absent.
Do not sum overlapping task times or infer TTFT from pull time.

The example proxy accepts independent `--glm-token-load` and
`--glm-prefix-affinity` flags. The latter only breaks equal-load ties using a
bounded history of producer block hints. A hint never bypasses cache validation.
Do not replace a production proxy merely to change Mooncake replica selection.
