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
from veomni.data import data_collator
from veomni.models.configuration_base import as_veomni_config
from veomni.models.transformers.qwen4_exp import qsa_metadata
from veomni.models.transformers.qwen4_exp.generated import patched_modeling_qwen4_exp_npu as modeling
from veomni.models.transformers.qwen4_exp.qhc_fusion import validate_qhc_modules
from veomni.ops.kernels.qsa_indexer.ascendc import select_block_starts


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _vision_sample(image, video):
    # The video appears first in the prompt but last in the merged ViT input.
    ids = torch.tensor([1, 121, 121, 2, 120, 3, 4, 5])
    sample = {
        "input_ids": ids,
        "labels": ids.clone(),
        "position_ids": torch.arange(len(ids)).expand(3, -1),
        "image_mask": (ids == 120) & image,
        "video_mask": (ids == 121) & video,
    }
    if image:
        sample.update(pixel_values=torch.randn(4, 96), image_grid_thw=torch.tensor([[1, 2, 2]]))
    if video:
        sample.update(pixel_values_videos=torch.randn(8, 96), video_grid_thw=torch.tensor([[2, 2, 2]]))
    return sample


@pytest.mark.parametrize("image,video", [(True, True), (False, True), (True, False), (False, False)])
def test_merge_vision_inputs_preserves_embeddings_and_gradients(monkeypatch, image, video):
    config = AutoConfig.from_pretrained("tests/toy_config/qwen4_exp_toy/config.json")
    config.text_config.ple_layer_ids = []
    as_veomni_config(config, validate=False)._set_ops_implementation(make_eager_ops_config(attn_implementation="sdpa"))
    model = modeling.Qwen4ExpModel(config)
    monkeypatch.setattr(type(modeling.get_parallel_state()), "fsdp_enabled", True)
    monkeypatch.setattr(model.language_model, "forward", lambda **kw: {"last_hidden_state": kw["inputs_embeds"]})
    sample = _vision_sample(image, video)
    calls = []
    model.visual.register_forward_pre_hook(lambda *_: calls.append(1))

    def run(merged):
        calls.clear()
        model.zero_grad(set_to_none=True)
        collate = data_collator.MainCollator(
            merge_vision_inputs=merged, metadata_collate_func=modeling.qwen4_exp_collate_metadata
        )
        output = model(**collate([sample])).last_hidden_state
        assert len(calls) == (1 if merged else 2)
        output.square().sum().backward()
        grads = {name: p.grad.clone() for name, p in model.visual.named_parameters() if p.requires_grad}
        return output.detach(), grads

    reference, grads = run(False)
    merged, merged_grads = run(True)
    torch.testing.assert_close(merged, reference)
    torch.testing.assert_close(merged_grads, grads, atol=1e-5, rtol=1e-4)


def test_merge_vision_inputs_pads_after_packing_before_sp_slice(monkeypatch):
    sample = _vision_sample(True, True)
    shards = []
    for rank in range(2):
        state = SimpleNamespace(sp_enabled=True, sp_size=2, sp_rank=rank)
        monkeypatch.setattr(data_collator, "get_parallel_state", Mock(return_value=state))
        collate = data_collator.MainCollator(
            merge_vision_inputs=True, metadata_collate_func=modeling.qwen4_exp_collate_metadata
        )
        batch = collate([sample])
        assert "pixel_values_videos" not in batch
        meta = batch["multimodal_metadata"]
        assert meta["merged_image_patches"] == 4
        assert meta["merged_grid_thw_list"] == [[1, 2, 2], [2, 2, 2]]
        assert meta["vit_merged_cu_seqlens"].tolist() == [0, 4, 8, 12, 16]
        assert meta["vit_merged_max_seqlen"] == 4
        shards.append(batch["pixel_values"])
    expected = torch.cat([sample["pixel_values"], sample["pixel_values_videos"], torch.zeros(4, 96)])
    torch.testing.assert_close(torch.cat(shards), expected)


def test_vision_dp_keeps_whole_frames_and_global_text_layout(monkeypatch):
    sample = _vision_sample(True, True)
    # The equal patch split would divide the second video time slice.
    ids = torch.tensor([1] + [121] * 6 + [120])
    sample.update(input_ids=ids, labels=ids.clone(), image_mask=ids == 120, video_mask=ids == 121)
    sample["pixel_values_videos"] = torch.randn(24, 96)
    sample["video_grid_thw"] = torch.tensor([[3, 2, 4]])

    def collate_metadata(batch, sp_pad, **kwargs):
        # Whole-frame partitioning must see the original 28 patches, not a 32-patch SP buffer.
        assert batch["pixel_values"].size(0) == 28
        assert sp_pad["pixel_values"] == 0
        modeling.qwen4_exp_collate_metadata(batch, sp_pad, **kwargs)

    shards = []
    for rank in range(2):
        state = SimpleNamespace(sp_enabled=True, sp_size=2, sp_rank=rank)
        monkeypatch.setattr(data_collator, "get_parallel_state", Mock(return_value=state))
        reference = data_collator.MainCollator(
            merge_vision_inputs=True, metadata_collate_func=modeling.qwen4_exp_collate_metadata
        )([sample])
        batch = data_collator.MainCollator(
            merge_vision_inputs=True, vision_dp_when_sp=True, metadata_collate_func=collate_metadata
        )([sample])
        for key in ("input_ids", "position_ids", "labels", "cu_seq_lens_q", "image_grid_thw", "video_grid_thw"):
            torch.testing.assert_close(batch[key], reference[key])
        meta = batch["multimodal_metadata"]
        assert meta["vit_merged_patch_counts"] == [12, 16]
        assert meta["merged_image_patches"] == 4
        assert meta["merged_grid_thw_list"] == ([[1, 2, 2], [1, 2, 4]] if rank == 0 else [[2, 2, 4]])
        assert meta["vit_merged_cu_seqlens"].tolist() == ([0, 4, 12] if rank == 0 else [0, 8, 16])
        shards.append(batch["pixel_values"])
    torch.testing.assert_close(torch.cat(shards), torch.cat([sample["pixel_values"], sample["pixel_values_videos"]]))


def test_vision_dp_falls_back_per_modality_when_frames_are_scarce(monkeypatch):
    sample = _vision_sample(True, True)
    for rank in range(2):
        state = SimpleNamespace(sp_enabled=True, sp_size=2, sp_rank=rank)
        monkeypatch.setattr(data_collator, "get_parallel_state", Mock(return_value=state))
        collate = data_collator.MainCollator(
            vision_dp_when_sp=True, metadata_collate_func=modeling.qwen4_exp_collate_metadata
        )
        batch = collate([sample])
        meta = batch["multimodal_metadata"]
        assert "vit_image_patch_counts" not in meta
        assert meta["vit_image_cu_seqlens"].tolist() == [0, 4, 8]
        expected = sample["pixel_values"] if rank == 0 else torch.zeros_like(sample["pixel_values"])
        torch.testing.assert_close(batch["pixel_values"], expected)
        assert meta["vit_video_patch_counts"] == [4, 4]
        assert meta["vit_video_cu_seqlens"].tolist() == [0, 4]
        torch.testing.assert_close(batch["pixel_values_videos"], sample["pixel_values_videos"].chunk(2)[rank])


def test_merge_vision_inputs_preserves_packed_frame_boundaries():
    with pytest.raises(ValueError, match="vision metadata"):
        data_collator.MainCollator(merge_vision_inputs=True)
    collate = data_collator.MainCollator(
        merge_vision_inputs=True, metadata_collate_func=modeling.qwen4_exp_collate_metadata
    )
    first, second = _vision_sample(True, True), _vision_sample(True, False)
    second["image_grid_thw"] = torch.tensor([[1, 2, 4]])
    second["pixel_values"] = torch.randn(8, 96)
    second["image_mask"][5] = True
    batch = collate([first, second])
    expected = torch.cat([first["pixel_values"], second["pixel_values"], first["pixel_values_videos"]])
    torch.testing.assert_close(batch["pixel_values"], expected)
    assert batch["image_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 4]]
    assert batch["video_grid_thw"].tolist() == [[2, 2, 2]]
    meta = batch["multimodal_metadata"]
    assert meta["merged_image_patches"] == 12
    assert meta["vit_merged_cu_seqlens"].tolist() == [0, 4, 12, 16, 20]
    assert meta["vit_merged_max_seqlen"] == 8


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


@pytest.mark.parametrize(
    "rank, span, cu_q, cu_k",
    [
        (0, slice(0, 8), [0, 3, 8], [0, 3, 8]),
        (1, slice(3, 16), [0, 8], [0, 13]),
        (2, slice(3, 24), [0, 3, 8], [0, 16, 21]),
        (3, slice(24, 32), [0, 8], [0, 8]),
    ],
)
def test_kv_allgather_preserves_causal_prefix_and_sample_boundaries(rank, span, cu_q, cu_k):
    # The second sample spans three ranks. The fourth rank starts a new sample.
    meta = qsa_metadata.prepare_full_attention_metadata([3, 16, 5, 8], rank, 8, torch.device("cpu"))
    assert meta.kv_span == span
    assert meta.fa_kwargs["cu_seq_lens_q"].tolist() == cu_q
    assert meta.fa_kwargs["cu_seq_lens_k"].tolist() == cu_k


def test_kv_allgather_rejects_top_left_mask_before_communication(monkeypatch):
    monkeypatch.setattr(qsa_metadata, "flash_attn_supports_top_left_mask", lambda: True)
    with pytest.raises(ValueError, match="bottom-right"):
        qsa_metadata.prepare_full_attention_metadata([16], rank=0, local_seq_len=8, device=torch.device("cpu"))


def _full_attention_text_model(implementation):
    config = AutoConfig.from_pretrained("tests/toy_config/qwen4_exp_toy").text_config
    config.ple_layer_ids = []
    config.qsa_full_attention = True
    config.full_attention_sp_implementation = implementation
    config.layer_types = ["full_attention"] * config.num_hidden_layers
    as_veomni_config(config, validate=False)._set_ops_implementation(make_eager_ops_config())
    return modeling.Qwen4ExpTextModel(config)


def test_kv_allgather_reuses_local_boundaries_across_layers_and_recomputation(monkeypatch):
    model = _full_attention_text_model("kv_allgather")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    state = SimpleNamespace(ulysses_enabled=True, ulysses_group=None, ulysses_rank=1, ulysses_size=2, cp_enabled=False)
    monkeypatch.setattr(modeling, "get_parallel_state", lambda: state)
    monkeypatch.setattr(modeling, "all_gather_kv", lambda x, group: torch.cat((x, x), dim=2))
    prepare = Mock(wraps=qsa_metadata.prepare_full_attention_metadata)
    monkeypatch.setattr(modeling, "prepare_full_attention_metadata", prepare)

    def attention(module, q, k, v, mask, **kwargs):
        assert kwargs["skip_ulysses"]
        assert q.size(2) == 8 and k.size(2) == v.size(2) == 11
        assert kwargs["cu_seq_lens_q"].tolist() == [0, 3, 8]
        assert kwargs["cu_seq_lens_k"].tolist() == [0, 6, 11]
        assert (kwargs["max_length_q"], kwargs["max_length_k"]) == (5, 6)
        return q.transpose(1, 2), None

    fa = Mock(impl="flash_attention_2", side_effect=attention)
    for layer in model.layers:
        monkeypatch.setattr(layer.self_attn, "veomni_full_attn", fa)
    bounds = torch.tensor([0, 5, 11, 16], dtype=torch.int32)
    output = model(
        input_ids=torch.arange(8)[None] + 3,
        position_ids=torch.tensor([[3, 4, 5, 0, 1, 2, 3, 4]]),
        cu_seq_lens_q=bounds,
        use_cache=False,
    )
    output.last_hidden_state.sum().backward()
    assert fa.call_count == 2 * len(model.layers)
    prepare.assert_called_once()


def test_full_attention_completes_packed_boundaries_and_bypasses_indexer(monkeypatch):
    model = _full_attention_text_model("ulysses")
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
    meta = qsa_metadata.prepare_qsa_metadata(1, 8, 4, rank, 2, torch.device("cpu"), bounds)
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
