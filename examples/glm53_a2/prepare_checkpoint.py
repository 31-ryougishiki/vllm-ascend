# SPDX-License-Identifier: Apache-2.0
"""Export a prefix of a sharded GLM-5.3 ModelSlim checkpoint on CPU."""

import argparse
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def layer_id(name: str) -> int:
    """Global weights and quantization metadata precede every decoder layer."""
    if name.startswith("model.layers."):
        return int(name.split(".", 3)[2])
    return -1


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def export_checkpoint(source: Path, target: Path, layers: int) -> None:
    config = json.loads((source / "config.json").read_bytes())
    if config.get("model_type") != "glm_moe_dsa":
        raise ValueError("Expected a GLM-5.3 checkpoint with model_type=glm_moe_dsa")
    depth = config["num_hidden_layers"]
    if not 1 <= layers < depth:
        raise ValueError(f"--layers must be between 1 and {depth - 1}")
    for key in ("indexer_types", "mlp_layer_types", "index_topk_pattern"):
        if config.get(key) is not None:
            config[key] = config[key][:layers]
    config.update(num_hidden_layers=layers, num_nextn_predict_layers=0)
    description = json.loads((source / "quant_model_description.json").read_bytes())
    indices = list(source.glob("*.safetensors.index.json"))
    if len(indices) != 1:
        raise ValueError("Expected exactly one safetensors weight index")
    weights = json.loads(indices[0].read_bytes())["weight_map"]
    shards = defaultdict(list)
    retained_layers = set()
    for name, filename in weights.items():
        index = layer_id(name)
        if index < layers:
            if Path(filename).name != filename:
                raise ValueError(f"Expected a top-level weight shard, got {filename}")
            shards[filename].append(name)
            if index >= 0:
                retained_layers.add(index)
    required = {"model.embed_tokens.weight", "model.norm.weight"}
    if not config.get("tie_word_embeddings", False):
        required.add("lm_head.weight")
    if required.difference(weights) or retained_layers != set(range(layers)):
        raise ValueError("Checkpoint index is missing a retained layer or a required global weight")

    weight_map = {}
    total_size = 0
    for i, (filename, names) in enumerate(sorted(shards.items()), 1):
        output_name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        print(f"[{i}/{len(shards)}] {filename} -> {output_name}", flush=True)
        with safe_open(source / filename, framework="pt", device="cpu") as shard:
            tensors = {name: shard.get_tensor(name) for name in names}
            save_file(tensors, target / output_name, metadata=shard.metadata() or {"format": "pt"})
            total_size += sum(tensor.nbytes for tensor in tensors.values())
            del tensors
        weight_map.update(dict.fromkeys(names, output_name))

    for path in source.iterdir():
        if path.name == "optional" and path.is_dir():
            shutil.copytree(path, target / "optional")
        elif path.is_file() and path.suffix in {".json", ".jinja", ".model", ".txt", ".py", ".tiktoken"}:
            if path != indices[0] and path.name not in {"config.json", "quant_model_description.json"}:
                shutil.copy2(path, target / path.name)
    write_json(target / "config.json", config)
    write_json(target / "quant_model_description.json", {k: v for k, v in description.items() if layer_id(k) < layers})
    write_json(
        target / "model.safetensors.index.json", {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    )
    print(f"Retained {layers}/{depth} decoder layers, {total_size / 2**30:.2f} GiB of indexed tensors.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local sharded GLM-5.3 W8A8 or W8A8C8 ModelSlim directory")
    parser.add_argument("output", type=Path, help="New directory for the reduced checkpoint")
    parser.add_argument("--layers", type=int, default=8, help="Number of initial decoder layers to keep (default: 8)")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(source):
        parser.error("Choose a new output directory outside the source checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".glm53-") as temp:
        checkpoint = Path(temp) / "checkpoint"
        checkpoint.mkdir()
        export_checkpoint(source, checkpoint, args.layers)
        checkpoint.rename(output)
    print(f"Checkpoint ready at {output}")


if __name__ == "__main__":
    main()
