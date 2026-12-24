#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a clean v0.30.0-a3 container. Never replace the installed package.
set -eo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
mode=${1:-stock}
out=${2:?Usage: bash prepare.sh stock_or_rebuild /absolute/path/to/new/directory}
[[ "$mode" == stock || "$mode" == rebuild ]] || exit 2
[[ "$out" == /* && ! -e "$out" && ! -L "$out" ]] || {
    echo "Choose a new absolute output directory" >&2
    exit 2
}
cd /
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u
base=$(python3 - <<'PY'
from hashlib import sha256
from importlib import metadata, util
from pathlib import Path
from packaging.version import Version
for pkg in ("vllm", "vllm-ascend"):
    version = Version(metadata.version(pkg))
    if version.release != (0, 30, 0) and not (pkg == "vllm-ascend" and version.release == (0, 0, 0)):
        raise SystemExit(f"Expected v0.30.0, found {pkg} {version}")
base = Path(util.find_spec("vllm_ascend").origin).resolve().parent
# setup.py can emit 0.0.0 for an untagged Docker COPY. Verify the actual sources.
expected = {
    "attention/context_parallel/sfa_cp.py": "b67f8565aecb5af5af5c60ea46e2d45b86a0ae2736e1c305ad377e9f9ce24103",
    "attention/indexer.py": "dec8fd8059a4665327dcc984b11cd55aa178eecc22524377e997737f5b69598e",
    "models/deepseek_mtp.py": "13385f8e37becd56bd5a65679dae1b5f3c7a0d7513c04306b4f196e08c2ba130",
    "spec_decode/llm_base_proposer.py": "b4925648562de8cffd7bf678bf695d512c184d70484b949c42a40897793b8b07",
    "ascend_config.py": "8595413ba51a2545589d8900148e228293af73c38f4460e740d66fdf962f7d32",
    "attention/sfa_v1.py": "54357ea7189e849ec0aa62a7c4b6d80fe58f849047e111138be04c2981246aa7",
    "device/device_op.py": "f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9",
    "device/hardware_profile.py": "024ea110a1da68edd91658596b6e95e6e81230b3189f7abe6cabe460d34bd3d6",
    "distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py": "c4835b608eec85fafc976f4a688e64fd4823598c8f3fb81d38e4e07c98df641d",
}
for name, digest in expected.items():
    if sha256((base / name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Installed file differs from v0.30.0: {base / name}")
print(base)
PY
)
[[ "$root/vllm_ascend" != "$base" ]] || { echo "Use a fresh clone outside the image install" >&2; exit 1; }
grep -qE "__device_type__ *= *['\"]A3['\"]" "$base/_build_info.py"
test -f "$base/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so"
mkdir -p "$(dirname "$out")"
mkdir "$out"
cd "$root"
if [[ "$mode" == rebuild ]]; then
    # build_aclnn.sh sets safe.directory. Keep this local to the build.
    export GIT_CONFIG_GLOBAL="$out/build.gitconfig"
    export SOC_VERSION=ascend910_9391 VLLM_BATCH_INVARIANT=0
    if [[ ! -d csrc/third_party/catlass/include ]]; then
        git submodule update --init csrc/third_party/catlass
    fi
    test "$(git -C csrc/third_party/catlass rev-parse HEAD)" = 41bf90da655bba3c66d0acd7e00abe33960ecfd6
    bash csrc/build_aclnn.sh "$root" "$SOC_VERSION" 2>&1 | tee "$out/build.log"
fi
python3 - "$base" "$out" "$mode" <<'PY'
import shutil
import sys
from pathlib import Path
base, out = map(Path, sys.argv[1:3])
dest = out / "vllm_ascend"
# Preserve the image-specific Python extension, shared libraries and build info.
shutil.copytree(base, dest, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_cann_ops_custom"))
for rel in (
    "attention/context_parallel/sfa_cp.py",
    "attention/indexer.py",
    "models/deepseek_mtp.py",
    "spec_decode/llm_base_proposer.py",
    "ascend_config.py", "attention/sfa_v1.py", "device/device_op.py", "device/hardware_profile.py",
    "distributed/kv_transfer/kv_p2p/mooncake/block_ranges.py",
    "distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py",
):
    target = dest / rel
    if target.is_symlink() or not target.resolve().is_relative_to(dest.resolve()):
        raise SystemExit(f"Unexpected package symlink: {target}")
    shutil.copyfile(Path("vllm_ascend") / rel, target)
vendor = (Path("vllm_ascend") if sys.argv[3] == "rebuild" else base) / "_cann_ops_custom"
shutil.copytree(vendor, dest / "_cann_ops_custom", symlinks=True)
PY
cd /
vendor="$out/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
test -f "$vendor/op_api/lib/libcust_opapi.so"
printf 'export PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}\n' "$out" > "$out/activate.sh"
printf 'export ASCEND_CUSTOM_OPP_PATH=%q${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}\n' "$vendor" >> "$out/activate.sh"
printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n' "$vendor/op_api/lib" >> "$out/activate.sh"
source "$out/activate.sh"
python3 - "$out" <<'PY'
import sys
from pathlib import Path
import vllm_ascend
from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.device.device_config import get_ascend_device_type
assert Path(vllm_ascend.__file__).resolve().parent == Path(sys.argv[1]).resolve() / "vllm_ascend"
assert {"enable_glm_int8_qsfa", "enable_glm_index_overlap", "glm_o_proj_cache_stride",
        "enable_glm_mtp_loop", "enable_glm_mtp_top1"} <= AscendConfig.__dataclass_fields__.keys()
assert get_ascend_device_type().name == "A3"
print(vllm_ascend.__file__)
PY
git -C "$root" rev-parse HEAD > "$out/source.commit"
printf 'Prepared %s. In the launch shell run: source %q\n' "$mode" "$out/activate.sh"
