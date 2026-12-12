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

"""HyperMulticore routed SwiGLU experts on Ascend."""

from dataclasses import asdict
from weakref import WeakKeyDictionary

import torch
from torch import Tensor

from .....distributed.parallel_state import get_parallel_state
from .....utils import logging
from .....utils.env import get_env
from .megamoe_tuning import TUNING_ENV, activation_executor_class, parse_overrides


# The training mesh owns the cache lifetime. Each EP group reuses its workspace
# across serial layers; FSDP supplies the current layer's weights on every call.
_executors_by_mesh = WeakKeyDictionary()
logger = logging.get_logger(__name__)


def _get_executor(state, device, hidden_size, intermediate_size, num_experts, top_k):
    options = parse_overrides(get_env(TUNING_ENV))
    cache = _executors_by_mesh.setdefault(state.device_mesh, {})
    key = (state.ep_group, device, hidden_size, intermediate_size, num_experts, top_k, options)
    if key not in cache:
        from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions
        from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions

        executor_class = (
            MegaMoeExperts if options.activation_lanes is None else activation_executor_class(options.activation_lanes)
        )
        executor = executor_class(
            ep_group=state.ep_group,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=options.apply_probs_before_fc2),
            tuning_options=MegaMoeTuningOptions(
                dispatch_mode=options.dispatch_mode,
                dispatch_split=options.dispatch_split,
                combine_split=options.combine_split,
                initial_capacity_factor=options.initial_capacity_factor,
                capacity_growth_factor=options.capacity_growth_factor,
                scheduler=MegaMoeSchedulerOptions(queue_ready_lookahead=options.queue_ready_lookahead),
            ),
        )
        cache[key] = executor
        logger.info_rank0("MegaMoE effective tuning: %s", asdict(options))
    return cache[key]


def wrapper(
    hidden_states: Tensor,
    routing_weights: Tensor,
    selected_experts: Tensor,
    fc1_1_weight: Tensor,
    fc1_2_weight: Tensor,
    fc2_weight: Tensor,
    fc1_1_2_weight: Tensor,
    *,
    num_experts: int,
    swiglu_limit: float | None = None,
    assume_distinct_experts: bool = False,
) -> Tensor:
    """Dispatch to the EP group and let MegaMoE apply the router weights."""
    state = get_parallel_state()
    if not state.ep_enabled:
        raise ValueError("megamoe_npu requires expert parallelism (ep_size > 1).")
    if fc1_1_weight.numel() or fc1_2_weight.numel() or fc1_1_2_weight.ndim != 3:
        raise ValueError("megamoe_npu requires merged gate/up expert weights.")
    if swiglu_limit is not None:
        raise ValueError("megamoe_npu supports unclipped SwiGLU.")
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError("megamoe_npu requires BF16 hidden states.")
    hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    executor = _get_executor(
        state, hidden.device, hidden.shape[-1], fc2_weight.shape[-1], num_experts, selected_experts.shape[-1]
    )
    return executor(
        hidden,
        selected_experts.to(torch.int32).contiguous(),
        routing_weights.to(hidden.dtype).contiguous(),
        expert_weights=(fc1_1_2_weight, fc2_weight),
    )
