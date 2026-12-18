# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch.nn as nn
from vllm.model_executor.models.deepseek_v2 import GlmMoeDsaForCausalLM

from vllm_ascend.models.deepseek_mtp import AscendGlmMoeDsaForCausalLM
from vllm_ascend.models.glm53_41 import configure_glm53_prefill, skip_glm53_weight


@pytest.mark.parametrize("original,depth", [(78, 41), (41, 41), (38, 38), (36, 36)])
def test_glm53_prefill_depth_and_weight_boundary(original, depth):
    text = SimpleNamespace(
        model_type="glm_moe_dsa",
        num_hidden_layers=original,
        num_nextn_predict_layers=1,
        index_topk_freq=4,
        indexer_types=list(range(78)),
        mlp_layer_types=["dense"] * 3 + ["sparse"] * 75,
    )
    model = SimpleNamespace(hf_config=text, hf_text_config=text, get_model_arch_config=lambda: text.num_hidden_layers)
    config = SimpleNamespace(model_config=model, speculative_config=None)
    assert configure_glm53_prefill(config) == depth
    assert model.model_arch_config == text.num_hidden_layers == depth
    assert text.num_nextn_predict_layers == 0
    assert text.indexer_types == list(range(depth))
    assert text.mlp_layer_types.count("sparse") == depth - 3
    for name in (
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        f"model.layers.{depth - 1}.weight",
    ):
        assert not skip_glm53_weight(name, depth)
    assert skip_glm53_weight(f"model.layers.{depth}.self_attn.kv_b_proj.weight", depth)
    assert skip_glm53_weight("model.layers.78.eh_proj.weight", depth)


def test_glm53_prefill_does_not_relabel_mtp_or_another_glm():
    text = SimpleNamespace(model_type="glm_moe_dsa", num_hidden_layers=78)
    model = SimpleNamespace(hf_text_config=text, model="GLM-5.1")
    config = SimpleNamespace(model_config=model, speculative_config=object())
    assert configure_glm53_prefill(config) is None
    model.model = "GLM-5.3-W8A8C8"
    with pytest.raises(ValueError, match="MTP"):
        configure_glm53_prefill(config)
    assert text.num_hidden_layers == 78


@pytest.mark.parametrize("pp_size,local_layers", [(1, 75), (2, 39), (2, 36), (2, 0), (3, 24)])
def test_eplb_layer_count_matches_local_weights_only_for_v2_pp(pp_size, local_layers):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
    )
    original_count = 75 if local_layers else 0

    def init(self, *, vllm_config, prefix):
        nn.Module.__init__(self)
        assert vllm_config is config
        assert prefix == "target"
        self.num_moe_layers = original_count
        self.moe_layers = [object() for _ in range(local_layers)]

    with patch.object(GlmMoeDsaForCausalLM, "__init__", init):
        model = AscendGlmMoeDsaForCausalLM(vllm_config=config, prefix="target")

    expected = local_layers if pp_size > 1 else original_count
    assert model.num_moe_layers == expected
    assert len(model.moe_layers) == local_layers
