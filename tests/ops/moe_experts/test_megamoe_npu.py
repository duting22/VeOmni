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

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops.kernels.moe_experts.standard import megamoe, megamoe_shared
from veomni.ops.kernels.moe_experts.standard.megamoe_tuning import TUNING_ENV, parse_overrides


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "raw",
    [
        "null",
        '{"unknown":1}',
        '{"activation_lanes":true}',
        '{"activation_lanes":0}',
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
