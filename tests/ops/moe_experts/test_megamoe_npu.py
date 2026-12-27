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

"""Check routing, per-group executor settings and expert gradients on Ascend."""

import json
import sys
from contextlib import contextmanager
from importlib.resources import files
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.launch_utils import torchrun
from veomni.arguments import ProfileConfig, parse_args
from veomni.distributed.parallel_state import _init_parallel_state
from veomni.ops.kernels._ascend950 import Ascend950KernelRequirement
from veomni.ops.kernels.moe_experts.standard import eager, megamoe, megamoe_shared
from veomni.ops.kernels.moe_experts.standard.megamoe_tuning import _ACTIVATION_BUILD, TUNING_ENV, parse_overrides
from veomni.trainer.callbacks import trace_callback
from veomni.utils.device import IS_NPU_AVAILABLE, get_torch_device


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_megamoe_profile_micro_steps(monkeypatch, tmp_path):
    assert ProfileConfig().megamoe_micro_step == [0]
    config = tmp_path / "profile.yaml"
    config.write_text("megamoe_micro_step: 1\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train", str(config)])
    assert parse_args(ProfileConfig).megamoe_micro_step == [1]
    monkeypatch.setattr(sys, "argv", ["train", str(config), "--megamoe_micro_step", "0", "1"])
    assert parse_args(ProfileConfig).megamoe_micro_step == [0, 1]
    monkeypatch.setattr(sys, "argv", ["train", "--megamoe_micro_step=2"])
    assert parse_args(ProfileConfig).megamoe_micro_step == [2]
    for invalid in ([], [-1, 0], [True], [0, "1"]):
        with pytest.raises(ValueError, match="megamoe_micro_step"):
            ProfileConfig(megamoe_micro_step=invalid)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    ("enabled", "rank", "rank0_only", "indices", "expected_indices"),
    [
        (False, 0, True, [0, 1], []),
        (True, 0, True, [0, 1], [0, 1]),
        (True, 1, True, [0, 1], []),
        (True, 1, False, [0, 2], [0, 2]),
        (True, 0, True, [1], [1]),
    ],
)
def test_megamoe_profile_window(monkeypatch, tmp_path, enabled, rank, rank0_only, indices, expected_indices):
    profile = ProfileConfig(
        megamoe=enabled,
        start_step=2,
        end_step=4,
        rank0_only=rank0_only,
        trace_dir=str(tmp_path),
        megamoe_micro_step=indices,
        megamoe_max_pending_calls=3,
        megamoe_detailed_task_names=True,
    )
    profile.this_rank = False
    args = SimpleNamespace(
        train=SimpleNamespace(global_rank=rank, profile=profile),
        model=SimpleNamespace(ops_implementation=SimpleNamespace(moe_implementation="megamoe_npu")),
    )
    state = trace_callback.TrainerState()
    callback = trace_callback.ProfileTraceCallback(SimpleNamespace(args=args))
    traces = []

    @contextmanager
    def record(*, on_trace_ready, detailed_task_names, max_pending_calls):
        assert detailed_task_names and max_pending_calls == 3
        yield
        on_trace_ready(SimpleNamespace(export_chrome_trace=traces.append))

    monkeypatch.setattr(trace_callback, "IS_NPU_AVAILABLE", True)
    monkeypatch.setitem(
        sys.modules, "hyper_multicore.diagnostics.profiler", SimpleNamespace(mega_kernel_profile=record)
    )
    callback.on_train_begin(state)
    for step in range(1, 5):
        state.global_step = step
        callback.on_step_begin(state, micro_batches=[{}, {}, {}])
        for _ in range(3):
            with callback.micro_step_context(state):
                pass
        callback.on_step_end(state)

    assert traces == [
        tmp_path / "megamoe" / f"step{step}_micro{index}_rank{rank}.json"
        for step in (2, 3)
        for index in expected_indices
    ]
    if enabled:
        state.global_step = 2
        with pytest.raises(ValueError, match="out of range"):
            callback.on_step_begin(state, micro_batches=[{}])


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "raw",
    [
        "null",
        '{"unknown":1}',
        '{"activation_lanes":true}',
        '{"activation_lanes":0}',
        '{"apply_probs_before_fc2":"false"}',
        '{"combine_split":[]}',
    ],
)
def test_invalid_megamoe_options(raw):
    with pytest.raises(ValueError, match=TUNING_ENV):
        parse_overrides(raw)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    ("ep", "merged", "dtype", "limit", "message"),
    [
        (False, True, torch.bfloat16, None, "expert parallelism"),
        (True, False, torch.bfloat16, None, "merged gate/up"),
        (True, True, torch.float32, None, "BF16"),
        (True, True, torch.bfloat16, 7.0, "unclipped"),
    ],
)
def test_megamoe_rejects_incompatible_expert_inputs(monkeypatch, ep, merged, dtype, limit, message):
    monkeypatch.setattr(megamoe, "get_parallel_state", lambda: SimpleNamespace(ep_enabled=ep))
    x = torch.empty(3, 8, dtype=dtype)
    empty = x.new_empty(0)
    down = x.new_empty(2, 8, 4)
    gate_up = x.new_empty(2, 8, 8)
    gate, up = (empty, empty) if merged else gate_up.chunk(2, dim=1)
    with pytest.raises(ValueError, match=message):
        megamoe.wrapper(
            x,
            x.new_empty(3, 2),
            torch.zeros(3, 2, dtype=torch.long),
            gate,
            up,
            down,
            gate_up if merged else empty,
            num_experts=4,
            swiglu_limit=limit,
        )


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_shared_expert_without_route_readback_runs_once(monkeypatch):
    monkeypatch.setattr(megamoe_shared, "get_parallel_state", lambda: SimpleNamespace(ep_size=2))
    block = SimpleNamespace(
        gate=SimpleNamespace(num_experts=8),
        shared_expert=nn.Linear(4, 4),
        shared_expert_gate=nn.Linear(4, 1),
        experts=lambda x, ids, weights: x * 2,
    )
    x = torch.randn(3, 4, requires_grad=True)
    with patch.object(block.shared_expert, "forward", wraps=block.shared_expert.forward) as shared:
        routed, extra = megamoe_shared.overlap_shared_expert(block, x, None, None)
        shared.assert_called_once_with(x)
    torch.testing.assert_close(routed, x * 2)
    torch.testing.assert_close(extra, block.shared_expert(x) * block.shared_expert_gate(x).sigmoid())


def _compare_ep():
    import hyper_multicore

    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = torch.device("npu", rank)
    _init_parallel_state(
        dp_size=world_size, dp_shard_size=world_size, device_type="npu", extra_parallel_sizes=(world_size,)
    )
    # All ranks evaluate the same unsharded reference. Expert gradients must
    # include contributions from every source, unlike local input gradients.
    tokens, experts, hidden, width = 256, 8, 2560, 640
    dtype = torch.bfloat16
    torch.manual_seed(51)

    def sample(*shape):
        t = torch.randn(*shape, dtype=dtype, device=device)
        dist.broadcast(t, 0)
        return t

    x = sample(tokens, hidden).requires_grad_()
    w1 = (sample(experts, 2 * width, hidden) / hidden**0.5).requires_grad_()
    w2 = (sample(experts, hidden, width) / width**0.5).requires_grad_()
    rows = torch.arange(tokens, device=device)
    ids = torch.stack((rows % 4, 4 + (rows + 1) % 4), dim=1)
    probs = sample(tokens, 2).float().softmax(-1).to(dtype).requires_grad_()
    dy = sample(tokens, hidden)
    unused = x.new_empty(0)
    out = eager.wrapper(x, probs, ids, unused, unused, w2, w1, num_experts=experts)
    grads = torch.autograd.grad(out, (x, probs, w1, w2), dy)

    def local(t):
        return t.chunk(world_size)[rank].detach().contiguous()

    local_inputs = tuple(local(t).requires_grad_() for t in (x, probs, w1, w2))
    inputs, p, gate_up, down = local_inputs

    def experts_fn(h, selection, weights):
        return megamoe.wrapper(h, weights, selection, unused, unused, down, gate_up, num_experts=experts)

    block = SimpleNamespace(
        gate=SimpleNamespace(num_experts=experts),
        experts=experts_fn,
        shared_expert=nn.Linear(hidden, hidden, bias=False, device=device, dtype=dtype),
        shared_expert_gate=nn.Linear(hidden, 1, bias=False, device=device, dtype=dtype),
    )
    pull = {"dispatch_mode": "pull", "apply_probs_before_fc2": True}
    build = files(hyper_multicore).joinpath("build_info.json")
    if build.is_file() and json.loads(build.read_text()).get("build_commit") == _ACTIVATION_BUILD:
        pull["activation_lanes"] = 32
    for tuning in ("{}", json.dumps(pull)):
        with (
            patch.dict("os.environ", {TUNING_ENV: tuning}),
            patch.object(megamoe_shared, "_shared_stream", wraps=megamoe_shared._shared_stream) as stream,
        ):
            routed, shared = megamoe_shared.overlap_shared_expert(block, inputs, local(ids), p)
            stream.assert_called_once_with(device)
        assert shared.requires_grad
        actual = torch.autograd.grad(routed, local_inputs, local(dy))
        expected_shared = block.shared_expert(inputs) * block.shared_expert_gate(inputs).sigmoid()
        torch.testing.assert_close(shared, expected_shared)
        shared_params = (inputs, block.shared_expert.weight, block.shared_expert_gate.weight)
        torch.testing.assert_close(
            torch.autograd.grad(shared, shared_params, local(dy)),
            torch.autograd.grad(expected_shared, shared_params, local(dy)),
        )
        for name, value, ref in zip(
            ("output", "dx", "dp", "dw1", "dw2"), (routed, *actual), (out, *grads), strict=True
        ):
            target = local(ref).float()
            error = (value.float() - target).norm() / target.norm()
            assert error < 0.02, f"{name} relative L2: {error}"


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Requires two Ascend 950 devices")
def test_megamoe_ep_matches_unsharded_experts():
    if get_torch_device().device_count() < 2 or not Ascend950KernelRequirement().matches():
        pytest.skip("Requires two Ascend 950 devices")
    pytest.importorskip("hyper_multicore")
    torchrun(_compare_ep, 2)
