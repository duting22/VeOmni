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

"""Packed Qwen4-Exp attention and frozen PLE tables on Ascend."""

from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from transformers import AutoConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.launch_utils import torchrun
from tests.tools.training_utils import make_eager_ops_config
from veomni.checkpoint.dcp_checkpointer import ModelState
from veomni.data.data_collator import MainCollator
from veomni.distributed.parallel_state import _init_parallel_state, use_parallel_state
from veomni.models.configuration_base import as_veomni_config
from veomni.models.transformers.qwen4_exp.checkpoint_tensor_converter import (
    create_qwen4_exp_checkpoint_tensor_converter,
)
from veomni.models.transformers.qwen4_exp.generated import patched_modeling_qwen4_exp_npu as modeling
from veomni.models.transformers.qwen4_exp.host_ple import NodeSharedPLE, prefetch_host_tables
from veomni.models.transformers.qwen4_exp.qsa_metadata import prepare_qsa_metadata
from veomni.ops import VeomniOp
from veomni.ops.kernels._ascend950 import Ascend950KernelRequirement
from veomni.ops.kernels.ple_lookup import node_shared_host
from veomni.ops.kernels.ple_lookup.node_shared_host import prefetch
from veomni.utils.device import IS_NPU_AVAILABLE
from veomni.utils.save_safetensor_utils import get_model_save_state


@pytest.fixture(autouse=True)
def _require_ascend950():
    if not IS_NPU_AVAILABLE or not Ascend950KernelRequirement().matches():
        pytest.skip("Requires Ascend 950")


def _config():
    config = AutoConfig.from_pretrained("tests/toy_config/qwen4_exp_toy").text_config
    config.qsa_full_attention = True
    config.num_attention_heads, config.num_key_value_heads, config.head_dim = 4, 2, 128
    config.hidden_size = 256
    config.attention_dropout = 0.0
    config.rope_parameters.update(mrope_section=[8, 4, 4], partial_rotary_factor=0.25)
    config = as_veomni_config(config, validate=False)
    config._set_ops_implementation(
        make_eager_ops_config(attn_implementation="flash_attention_2", ple_lookup_implementation="node_shared_host")
    )
    return config


def _parallel_states():
    unsharded = _init_parallel_state(dp_size=2, dp_shard_size=2, device_type="npu")
    ulysses = _init_parallel_state(ulysses_size=2, device_type="npu", name="ulysses")
    return unsharded, ulysses


def _check_gdn_state_exchange():
    device = torch.device("npu", dist.get_rank())
    unsharded, sp = _parallel_states()
    torch.manual_seed(51)
    config = _config()
    config.gdn_sp_implementation = "state_exchange"
    config.linear_key_head_dim = config.linear_value_head_dim = 128
    config.linear_num_key_heads, config.linear_num_value_heads = 4, 8
    config._set_ops_implementation(
        make_eager_ops_config(
            causal_conv1d_implementation="fla_npu",
            chunk_gated_delta_rule_implementation="fla_npu",
            gdn_grouped_qk=True,
            fuse_gdn_pack_norm=True,
        )
    )
    layer = modeling.Qwen4ExpTextGatedDeltaNet(config, 0).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(1, 512, config.hidden_size, device=device, dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    with torch.no_grad():
        # Keep the state gradient across the cut large enough to test both directions.
        layer.A_log.fill_(-4)
        for t in (*layer.parameters(), x, dy):
            dist.broadcast(t, 0)
    local = slice(dist.get_rank() * 256, (dist.get_rank() + 1) * 256)
    for lengths, gate_tol in (([64, 320, 128], 0.015), ([255, 129, 128], 0.02), ([256, 256], 0.015)):
        cu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)
        layer.zero_grad(set_to_none=True)
        with use_parallel_state(unsharded):
            ref = x.detach().requires_grad_()
            expected = layer(ref, cu_seq_lens_q=cu, packed_seq_lens=lengths)
            expected.backward(dy)
            grads = {name: p.grad.float() for name, p in layer.named_parameters()}
        layer.zero_grad(set_to_none=True)
        with use_parallel_state(sp), patch.object(modeling, "coalesced_gather_aligned", side_effect=AssertionError):
            shard = x[:, local].detach().requires_grad_()
            actual = layer(shard, cu_seq_lens_q=cu, packed_seq_lens=lengths)
            actual.backward(dy[:, local].contiguous())
            reduced = {name: p.grad.float() for name, p in layer.named_parameters()}
            for grad in reduced.values():
                dist.all_reduce(grad)
        for name, got, want in [
            ("output", actual, expected[:, local]),
            ("dx", shard.grad, ref.grad[:, local]),
            *((name, reduced[name], grads[name]) for name in grads),
        ]:
            error = (got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-8)
            # Cutting a BF16 chunk after one token changes the gate reductions.
            tol = gate_tol if name in ("A_log", "dt_bias") else 0.015
            assert error < tol, f"{lengths} {name} relative L2: {error}"


def _check_full_attention(implementation):
    device = torch.device("npu", dist.get_rank())
    unsharded, ulysses = _parallel_states()
    torch.manual_seed(51)
    config = _config()
    config.full_attention_sp_implementation = implementation
    layer = modeling.Qwen4ExpTextAttention(config, 0).to(device=device, dtype=torch.bfloat16)
    rotary = modeling.Qwen4ExpTextRotaryEmbedding(config).to(device)
    # The middle document spans both ranks. Each side also has its own document boundary.
    lengths = [37, 121, 98]
    cu = torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)
    pos = torch.cat([torch.arange(n, device=device) for n in lengths])[None, None].expand(3, 1, -1)
    x = torch.randn(1, sum(lengths), config.hidden_size, device=device, dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    with torch.no_grad():
        for t in (*layer.parameters(), x, dy):
            dist.broadcast(t, 0)
    cos, sin = rotary(x, pos)
    params = {name: p for name, p in layer.named_parameters() if not name.startswith("indexer.")}
    with use_parallel_state(unsharded):
        ref = x.detach().requires_grad_()
        outputs = []
        for start, n in zip([0, *accumulate(lengths[:-1])], lengths, strict=True):
            part = slice(start, start + n)
            outputs.append(layer(ref[:, part], (cos[:, part], sin[:, part]), attention_mask=None)[0])
        expected = torch.cat(outputs, dim=1)
        expected.backward(dy)
        grads = {name: p.grad.float() for name, p in params.items()}
    layer.zero_grad(set_to_none=True)
    with (
        use_parallel_state(ulysses),
        patch.object(modeling, "all_gather_kv", wraps=modeling.all_gather_kv) as gather_kv,
        patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather,
        patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as exchange,
    ):
        start = dist.get_rank() * 128
        local = slice(start, start + 128)
        shard = x[:, local].detach().requires_grad_()
        actual = layer(
            shard,
            (cos[:, local], sin[:, local]),
            attention_mask=None,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=max(lengths),
            max_length_k=max(lengths),
            packed_seq_lens=lengths,
        )[0]
        assert gather_kv.call_count == (2 if implementation == "kv_allgather" else 0)
        actual.backward(dy[:, local].contiguous())
        if implementation == "ulysses_allgather":
            # Q, K, V and output, then their inverse exchanges in backward.
            exchange.assert_not_called()
            sent = [call.args[1].numel() for call in gather.call_args_list]
            half_q = 128 * (config.num_attention_heads // 2) * config.head_dim
            half_kv = 128 * (config.num_key_value_heads // 2) * config.head_dim
            assert sorted(sent) == sorted([half_q, half_kv, half_kv, half_q] * 2)
            assert all(call.kwargs["group"] is ulysses.ulysses_group for call in gather.call_args_list)
        reduced = {name: p.grad.float() for name, p in params.items()}
        for grad in reduced.values():
            dist.all_reduce(grad)
    for name, got, want in [
        ("output", actual, expected[:, local]),
        ("dx", shard.grad, ref.grad[:, local]),
        *((key, reduced[key], grads[key]) for key in params),
    ]:
        error = (got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-8)
        assert error < 0.015, f"{name} relative L2: {error}"
    assert all(p.grad is None for p in layer.indexer.parameters())


def _check_merged_vision():
    device = torch.device("npu", dist.get_rank())
    _, ulysses = _parallel_states()
    torch.manual_seed(42)
    config = AutoConfig.from_pretrained("tests/toy_config/qwen4_exp_toy")
    config.text_config.ple_layer_ids = []
    config.vision_config.hidden_size = 4 * 72
    as_veomni_config(config, validate=False)._set_ops_implementation(
        make_eager_ops_config(attn_implementation="flash_attention_2")
    )
    model = modeling.Qwen4ExpModel(config).to(device=device, dtype=torch.bfloat16)
    # The first video frame crosses the SP boundary after the 36 image patches.
    # Spatial merging produces nine image tokens, twelve video tokens and one pad.
    ids = torch.tensor([121] * 12 + [120] * 9 + [1] * 11)
    sample = {
        "input_ids": ids,
        "labels": ids.clone(),
        "position_ids": torch.arange(len(ids)).expand(3, -1),
        "image_mask": ids == 120,
        "video_mask": ids == 121,
        "pixel_values": torch.randn(36, 96),
        "pixel_values_videos": torch.randn(48, 96),
        "image_grid_thw": torch.tensor([[1, 6, 6]]),
        "video_grid_thw": torch.tensor([[2, 4, 6]]),
    }

    def run(merge, vision_dp=False):
        model.zero_grad(set_to_none=True)
        collate = MainCollator(
            merge_vision_inputs=merge,
            vision_dp_when_sp=vision_dp,
            metadata_collate_func=modeling.qwen4_exp_collate_metadata,
        )
        batch = torch.utils._pytree.tree_map_only(torch.Tensor, lambda x: x.to(device), collate([sample]))
        output = model(**batch).last_hidden_state
        output.float().square().sum().backward()
        grad = model.visual.blocks[0].attn.qkv.weight.grad.float()
        dist.all_reduce(grad)
        return output.detach().float(), grad

    with (
        use_parallel_state(ulysses),
        patch.object(
            model.language_model, "forward", side_effect=lambda **kw: {"last_hidden_state": kw["inputs_embeds"]}
        ),
    ):
        expected = run(False)
        merged = run(True)
        # The single image falls back to Ulysses while video frames stay local.
        separate = run(False, vision_dp=True)
        # The two ranks now own 36 and 48 patches. No vision head exchange
        # should run even though text sequence parallelism is still active.
        with patch(
            "veomni.ops.kernels.attention.ulysses.gather_seq_scatter_heads",
            side_effect=AssertionError("Unexpected Ulysses exchange for local vision"),
        ):
            local = run(True, vision_dp=True)
    for actual in (merged, separate, local):
        for name, got, want in zip(("output", "qkv_grad"), actual, expected, strict=True):
            error = (got - want).norm() / want.norm().clamp_min(1e-8)
            assert error < 0.015, f"{name} relative L2: {error}"


@torch.no_grad()
def _check_ulysses_indexer():
    from cann_ops_transformer import ops

    rank = dist.get_rank()
    device = torch.device("npu", rank)
    unsharded, ulysses = _parallel_states()
    config = _config()
    config.qsa_full_attention = False
    config.indexer_n_heads, config.indexer_kv_heads, config.indexer_head_dim = 16, 1, 128
    config.indexer_budget, config.indexer_compress_ratio = 32, 4
    torch.manual_seed(83)
    layer = modeling.Qwen4ExpTextQSAIndexer(config, 0).to(device=device, dtype=torch.bfloat16)
    lengths = [3, 190, 63]
    cu = torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)
    x = torch.randn(1, sum(lengths), config.hidden_size, device=device, dtype=torch.bfloat16)
    for t in (*layer.parameters(), x):
        dist.broadcast(t, 0)
    phase = torch.arange(sum(lengths), device=device, dtype=torch.float32)[None, :, None].expand(1, -1, 32)
    cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
    # Reuse packed boundaries across layers, but recompute the selection for new inputs.
    inputs = (x, x.flip(1))
    with use_parallel_state(unsharded):
        expected = [layer(h, (cos, sin), None, None, cu, packed_seq_lens=lengths) for h in inputs]
    with (
        use_parallel_state(ulysses),
        patch.object(ops, "lightning_indexer_metadata", wraps=ops.lightning_indexer_metadata) as build,
    ):
        layer.veomni_qsa_indexer = VeomniOp("qsa_indexer", "standard", "ascendc")
        local = slice(rank * 128, (rank + 1) * 128)
        meta = prepare_qsa_metadata(1, 128, 4, rank, 2, device, cu, lengths)
        for h, ref in zip(inputs, expected, strict=True):
            actual = layer(
                h[:, local], (cos[:, local], sin[:, local]), None, None, cu, packed_seq_lens=lengths, qsa_metadata=meta
            )
            # Block order is immaterial. Include the uncompressed causal tail.
            torch.testing.assert_close(actual.sort().values, ref[:, local].sort().values)
        build.assert_called_once()


def _check_shared_ple(tmp_path):
    rank = dist.get_rank()
    device = torch.device("npu", rank)
    group = dist.new_group(backend="gloo")
    unsharded, ulysses = _parallel_states()
    config = _config()
    config.ple_layer_ids = [2, 4]  # Only layer 2 exists in this two-layer model.
    model = torch.nn.Module()
    model.config = config
    model.proj = torch.nn.Linear(8, 8, device=device)
    embedding = modeling.Qwen4ExpTextNGramEmbedding(config, config.ple_embed_dim, 1).to(device)
    model.embedding = embedding
    model.layers = [None, SimpleNamespace(ple=SimpleNamespace(ple_embedding=embedding))]
    rows, width = embedding.rows_per_checkpoint_shard, embedding.host_width
    parts = config.split_ngram_parts
    weight = torch.arange(parts * rows * width, dtype=torch.float32).view(-1, width) / 31
    keys = [f"embedding.ngram_embedding.shard_{i}.weight" for i in range(parts)]
    if rank == 0:
        save_file(dict(zip(keys, weight.chunk(parts), strict=True)), str(tmp_path / "model.safetensors"))
    ids = torch.arange(11, 27, device=device)[None]
    cu = torch.tensor([0, 3, 13, 16], dtype=torch.int32, device=device)
    with use_parallel_state(unsharded):
        expected_ids = embedding.ngram_ids(ids, None, cu, None).chunk(2, dim=1)[rank]
    expected_rows = weight[expected_ids.cpu().long()].bfloat16()
    worker_devices = set()
    for dtype in (torch.float32, torch.bfloat16):
        storage = NodeSharedPLE(model, tmp_path, group, dtype)
        model._node_shared_ple = storage
        try:
            table = embedding.host_table
            assert set(storage.checkpoint_views()) == set(keys[rank::2])
            converter = create_qwen4_exp_checkpoint_tensor_converter(model)
            for key in keys:
                assert converter.should_skip_without_loading(key)
                converter.record_skip_without_loading(key)
            assert converter.ignored_mtp_tensors == 0
            assert not converter.should_skip_without_loading("proj.weight")
            assert not set(keys).intersection(ModelState(model, trainable_only=True).state_dict())
            exported = get_model_save_state(model, dict.fromkeys(keys, 0))
            assert set(exported) == set(keys[rank::2])
            for i in range(rank, parts, 2):
                torch.testing.assert_close(exported[keys[i]], weight.chunk(parts)[i].bfloat16())
            for view in storage.checkpoint_views(loading=True).values():
                assert view.dtype == dtype and view.untyped_storage().nbytes() == view.nbytes
            # Replay the first request after a second lookup has used the reader's scratch space.
            with patch.object(table.reader, "gather", wraps=table.reader.gather) as gather:
                with use_parallel_state(ulysses):
                    requests = prefetch_host_tables(model, ids.chunk(2, dim=1)[rank], torch.bfloat16, cu)
                assert set(requests) == {1}
                req = requests[1]
                edge = torch.tensor([-1, rows - 1, rows, parts * rows], dtype=torch.int32, device=device)
                other = prefetch(table, edge, torch.bfloat16)
                target = torch.zeros(4, width, dtype=torch.bfloat16)
                target[1:3] = weight[rows - 1 : rows + 1]
                torch.testing.assert_close(other.take().cpu(), target)
                torch.testing.assert_close(req.take().cpu(), expected_rows)
                grad = torch.ones(1, device=device)
                assert req.prefetch_backward(grad) is grad
                torch.testing.assert_close(req.take().cpu(), expected_rows)
                assert gather.call_count == 2
                torch.testing.assert_close(gather.call_args_list[0].args[0], expected_ids.cpu().flatten())
            storage.begin_restore()
            with pytest.raises(ValueError, match="loaded table"):
                prefetch(table, edge, torch.bfloat16)
            checkpoint = ModelState(model, loading=True)
            state = checkpoint.state_dict()
            for key in keys[rank::2]:
                state[key] = torch.full_like(state[key], rank + 1)
            checkpoint.load_state_dict(state)
            # The other process owns the adjacent checkpoint shard in this shared mapping.
            actual = prefetch(table, edge, torch.float32).take().cpu()
            torch.testing.assert_close(actual[:, 0], torch.tensor([0.0, 1.0, 2.0, 0.0]))
            worker_devices.add(table.reader.worker.submit(torch.npu.current_device).result())
        finally:
            storage.close()
    assert worker_devices == {device.index}, f"Expected PLE worker on {device}, got {worker_devices}"


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="accelerator"))
def test_gdn_state_exchange_matches_unsharded():
    pytest.importorskip("fla_npu")
    torchrun(_check_gdn_state_exchange, 2)


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="accelerator"))
@pytest.mark.parametrize("implementation", ["ulysses", "ulysses_allgather", "kv_allgather"])
def test_sp_full_attention_matches_separate_documents(implementation):
    torchrun(_check_full_attention, 2, implementation)


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="accelerator"))
def test_ulysses_merged_vision_matches_separate_forwards():
    torchrun(_check_merged_vision, 2)


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="accelerator"))
def test_node_shared_ple_lookup_replay_and_restore(tmp_path):
    torchrun(_check_shared_ple, 2, tmp_path)


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=1, device="accelerator"))
@pytest.mark.parametrize("fail_ids,fail_rows", [(True, False), (False, True), (True, True)])
def test_ple_pageable_fallback_and_replay(fail_ids, fail_rows):
    device = torch.device("npu", torch.npu.current_device())
    weight = torch.arange(64, dtype=torch.float32).view(8, 8)
    reader = node_shared_host.HostTableReader(weight, 8, 8, device)
    table = SimpleNamespace(ready=True, device=device, reader=reader)
    ids = torch.tensor([6, 2, 0], device=device)
    expected = weight[[6, 2, 0]].bfloat16()
    empty = torch.empty

    def allocate(*args, **kwargs):
        if kwargs.get("pin_memory") and (fail_ids if kwargs["dtype"] == ids.dtype else fail_rows):
            raise torch.OutOfMemoryError("pinned allocation failed")
        return empty(*args, **kwargs)

    try:
        with (
            patch.object(torch, "empty", allocate),
            patch.object(reader, "gather", wraps=reader.gather) as gather,
            patch.object(node_shared_host.logger, "warning") as warn,
        ):
            for _ in range(2):
                request = prefetch(table, ids, torch.bfloat16)
                torch.testing.assert_close(request.take().cpu(), expected, rtol=0, atol=0)
                assert gather.call_args.args[0].is_pinned() == (not fail_ids)
                assert request.rows.is_pinned() == (not fail_rows)
                request.prefetch_backward(None)
                torch.testing.assert_close(request.take().cpu(), expected, rtol=0, atol=0)
            assert warn.call_count == fail_ids + fail_rows
        recovered = prefetch(table, ids, torch.bfloat16)
        assert recovered.rows.is_pinned()
        torch.testing.assert_close(recovered.take().cpu(), expected, rtol=0, atol=0)
    finally:
        reader.close()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=1, device="accelerator"))
def test_ple_buffer_propagates_other_errors():
    reader = node_shared_host.HostTableReader(torch.zeros(1, 1), 1, 1, torch.device("npu", torch.npu.current_device()))
    try:
        with patch.object(torch, "empty", side_effect=RuntimeError("invalid device")) as allocate:
            with pytest.raises(RuntimeError, match="invalid device"):
                reader.allocate_buffer("ids", (4,), torch.long)
            allocate.assert_called_once()
        errors = [torch.OutOfMemoryError("pinned OOM"), torch.OutOfMemoryError("pageable OOM")]
        with (
            patch.object(torch, "empty", side_effect=errors),
            pytest.raises(torch.OutOfMemoryError, match="pageable OOM"),
        ):
            reader.allocate_buffer("rows", (4, 8), torch.bfloat16)
    finally:
        reader.close()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="accelerator"))
def test_ulysses_ascendc_indexer_matches_unsharded_eager():
    pytest.importorskip("cann_ops_transformer")
    torchrun(_check_ulysses_indexer, 2)
