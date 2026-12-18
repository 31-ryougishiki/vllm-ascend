# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 prefill benchmark only. The truncated model is not suitable for generation."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


BENCHMARK_DEPTHS = (41, 38, 36)


def configure_glm53_prefill(vllm_config: "VllmConfig") -> int | None:
    """Shorten the model before PP partitioning, KV sizing and layer construction."""
    model = vllm_config.model_config
    text = getattr(model, "hf_text_config", None)
    if getattr(text, "model_type", None) != "glm_moe_dsa":
        return None
    depth = getattr(text, "num_hidden_layers", None)
    # GLM-5 and 5.1 share the architecture. Some early quantized exports
    # only identify 5.3 in the checkpoint path.
    if depth == 78:
        name = str(getattr(model, "model", "")).lower().replace("-", "").replace("_", "").replace(".", "")
        if getattr(text, "index_topk_freq", None) != 4 and "glm53" not in name:
            return None
        depth = BENCHMARK_DEPTHS[0]
    elif depth not in BENCHMARK_DEPTHS:
        return None
    if vllm_config.speculative_config is not None:
        raise ValueError("The GLM-5.3 prefill benchmark excludes MTP. Remove --speculative-config.")

    for config in (text, model.hf_config):
        config.num_hidden_layers = depth
        config.num_nextn_predict_layers = 0
        for field in ("indexer_types", "mlp_layer_types", "layer_types", "index_topk_pattern"):
            values = getattr(config, field, None)
            if isinstance(values, (list, tuple, str)):
                setattr(config, field, values[:depth])
    # ModelConfig caches the depth separately from the HF config.
    model.model_arch_config = model.get_model_arch_config()
    return depth


def skip_glm53_weight(name: str, depth: int) -> bool:
    """Keep embeddings, final norm, LM head and the original layer numbering."""
    if depth not in BENCHMARK_DEPTHS or not name.startswith("model.layers."):
        return False
    layer = name.split(".", 3)[2]
    return layer.isdecimal() and int(layer) >= depth
