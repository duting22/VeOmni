# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen4-Exp routing, attention dispatch and frozen table contracts."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.training_utils import make_eager_ops_config
from veomni.checkpoint.dcp_checkpointer import _FrozenHostStager
from veomni.models.configuration_base import as_veomni_config
from veomni.models.transformers.qwen4_exp.generated import patched_modeling_qwen4_exp_npu as modeling
from veomni.models.transformers.qwen4_exp.qhc_fusion import validate_qhc_modules
from veomni.models.transformers.qwen4_exp.qsa_metadata import prepare_qsa_metadata
from veomni.ops.kernels.qsa_indexer.ascendc import select_block_starts


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_gdn_pack_norm_requires_fla_npu_recurrence():
    with pytest.raises(ValueError, match="fuse_gdn_pack_norm.*fla_npu"):
        make_eager_ops_config(fuse_gdn_pack_norm=True)


@pytest.mark.parametrize("tokens,experts,k,world", [(3, 7, 2, 4), (13, 512, 10, 16)])
def test_round_robin_is_balanced_across_ep_ranks(tokens, experts, k, world):
    model = SimpleNamespace(
        config=SimpleNamespace(num_experts=experts, num_experts_per_tok=k), _round_robin_cache=None
    )
    ids = []
    for rank in range(world):
        selected = modeling._qwen4_exp_round_robin_ids(model, tokens, rank, torch.device("cpu"))
        assert modeling._qwen4_exp_round_robin_ids(model, tokens, rank, torch.device("cpu")) is selected
        ids.append(selected)
    flat = torch.cat(ids).flatten()
    torch.testing.assert_close(flat, torch.arange(tokens * world * k) % experts)
    counts = flat.bincount(minlength=experts)
    assert counts.max() - counts.min() <= 1


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("forced", [False, True])
def test_router_uses_learned_probabilities_and_gradients(normalize, forced):
    config = SimpleNamespace(hidden_size=3, num_experts=5, num_experts_per_tok=2, norm_topk_prob=normalize)
    router = modeling.Qwen4ExpTextTopKRouter(config)
    with torch.no_grad():
        router.weight.copy_(torch.arange(15).reshape(5, 3) / 10)
    x = torch.tensor([[1.0, 0.5, 0.2], [0.1, -0.2, -1.0]], requires_grad=True)
    ids = torch.tensor([[0, 1], [3, 4]]) if forced else None
    logits, weights, chosen = router(x, ids)
    expected_logits = x @ router.weight.T
    expected_ids = ids if forced else torch.tensor([[4, 3], [0, 1]])
    expected = expected_logits.softmax(-1).gather(1, expected_ids)
    if normalize:
        expected = expected / expected.sum(-1, keepdim=True)
    torch.testing.assert_close(chosen, expected_ids)
    torch.testing.assert_close(logits, expected_logits)
    torch.testing.assert_close(weights, expected)
    args = (x, router.weight)
    torch.testing.assert_close(
        torch.autograd.grad(weights[:, 0].sum(), args), torch.autograd.grad(expected[:, 0].sum(), args)
    )


def test_full_attention_completes_packed_boundaries_and_bypasses_indexer(monkeypatch):
    config = AutoConfig.from_pretrained("tests/toy_config/qwen4_exp_toy/config.json").text_config
    config.ple_layer_ids = []
    config.qsa_full_attention = True
    config.layer_types = ["full_attention"] * config.num_hidden_layers
    as_veomni_config(config, validate=False)._set_ops_implementation(make_eager_ops_config())
    model = modeling.Qwen4ExpTextModel(config)
    bounds = torch.tensor([0, 3, 16], dtype=torch.int32)
    calls = []

    def attention(module, q, k, v, mask, **kwargs):
        assert mask is None
        torch.testing.assert_close(kwargs["cu_seq_lens_q"], bounds)
        torch.testing.assert_close(kwargs["cu_seq_lens_k"], bounds)
        assert kwargs["max_length_q"] == kwargs["max_length_k"] == 13
        calls.append(q.shape)
        return q.transpose(1, 2), None

    for layer in model.layers:
        monkeypatch.setattr(layer.self_attn.indexer, "forward", Mock(side_effect=AssertionError("unexpected indexer")))
        monkeypatch.setattr(layer.self_attn, "veomni_full_attn", Mock(impl="flash_attention_2", side_effect=attention))

    output = model(input_ids=torch.arange(16)[None] + 3, cu_seq_lens_q=bounds, use_cache=False)
    output.last_hidden_state.sum().backward()
    assert len(calls) == len(model.layers)
    for layer in model.layers:
        assert layer.self_attn.q_proj.weight.grad is not None
        assert all(p.grad is None for p in layer.self_attn.indexer.parameters())


@pytest.mark.parametrize("rank", [0, 1])
def test_indexer_metadata_survives_dataclass_rebuild_and_respects_shard_prefix(rank):
    # The second document crosses the rank boundary. The first and last are too short for a complete block.
    bounds = torch.tensor([0, 3, 14, 16], dtype=torch.int32)
    meta = prepare_qsa_metadata(1, 8, 4, rank, 2, torch.device("cpu"), bounds)
    rebuilt = replace(meta, block_starts=meta.block_starts.clone())
    layout = rebuilt.ascendc_indexer_layout
    assert layout is meta.ascendc_indexer_layout
    q = torch.zeros((1, 8, 2, 128), dtype=torch.bfloat16)
    starts = select_block_starts(
        q,
        q.new_zeros(2, 128),
        meta.block_starts,
        meta.block_segment_ids,
        meta.local_segment_ids,
        meta.local_segment_starts,
        layout=layout,
        topk=2,
    )
    # The two complete blocks are [3, 6] and [7, 10]. Each becomes visible at its last token.
    expected = [[3 if 6 <= i < 14 else -1, 7 if 10 <= i < 14 else -1] for i in range(rank * 8, rank * 8 + 8)]
    torch.testing.assert_close(starts, torch.tensor([expected], dtype=torch.int32))


def test_async_checkpoint_borrows_only_frozen_host_views():
    key = "ple.ngram_embedding.shard_0.weight"
    table = torch.randn(4, 8)
    weight = torch.randn(8, 8)
    state = {"model": {key: table, "proj.weight": weight}, "optimizer": {"step": 5}}
    writer = Mock()
    staged_weight = weight.clone()
    writer.stage.return_value = {"model": {"proj.weight": staged_weight}}
    staged = _FrozenHostStager(writer, (key,)).stage(state)
    writer.stage.assert_called_once_with({"model": {"proj.weight": weight}, "optimizer": {"step": 5}})
    assert staged["model"][key] is state["model"][key] is table
    assert staged["model"]["proj.weight"] is staged_weight


def test_qhc_fusion_rejects_projections_with_hooks_or_bias():
    config = AutoConfig.from_pretrained("tests/toy_config/qwen4_exp_toy").text_config
    as_veomni_config(config, validate=False)._set_ops_implementation(make_eager_ops_config())
    qhc = modeling.Qwen4ExpTextGatedResidual(config)
    validate_qhc_modules(qhc, "ascendc")
    with qhc.hc_norm.register_forward_hook(lambda *_: None), pytest.raises(ValueError, match="hooks"):
        validate_qhc_modules(qhc, "ascendc")
    proj = qhc.block_inject_weight
    qhc.block_inject_weight = torch.nn.Linear(proj.in_features, proj.out_features, bias=True)
    with pytest.raises(ValueError, match="bias-free"):
        validate_qhc_modules(qhc, "ascendc")
