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

"""Opt-in, job-wide MegaMoE tuning; no HyperMulticore import on the default path."""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from types import SimpleNamespace


TUNING_ENV = "VEOMNI_MEGAMOE_TUNING"
_ACTIVATION_BUILD = "1065f23ed66929b45baa8c2de3168cd825862b35"


@dataclass(frozen=True)
class MegaMoeOverrides:
    """Immutable effective options for the job's MegaMoE executors."""

    # Preserve VeOmni's existing defaults, which differ from upstream defaults.
    dispatch_mode: str = "push"
    dispatch_split: int = 4096
    combine_split: int = 4096
    queue_ready_lookahead: int = 8
    initial_capacity_factor: float | None = None
    capacity_growth_factor: float | None = None
    activation_lanes: int | None = None
    apply_probs_before_fc2: bool = False


@lru_cache(maxsize=16)
def parse_overrides(raw: str) -> MegaMoeOverrides:
    """Parse once per environment value; upstream validates the public options."""
    try:
        values = json.loads(raw)
        if not isinstance(values, dict):
            raise ValueError("expected a JSON object")
        options = MegaMoeOverrides(**values)
        if not isinstance(options.apply_probs_before_fc2, bool):
            raise ValueError("apply_probs_before_fc2 must be a JSON boolean")
        lanes = options.activation_lanes
        if lanes is not None and (type(lanes) is not int or lanes <= 0):
            raise ValueError("activation_lanes must be a positive integer or null")
        # This value participates in the executor cache key. Reject JSON arrays
        # and objects here, instead of failing later with an unhashable key.
        hash(options)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {TUNING_ENV}: {error}") from error
    return options


@lru_cache(maxsize=16)
def activation_executor_class(lanes: int):
    """Use the validated A5 BF16 persistent activation path for this executor.

    The private adapter is deliberately pinned. Public tuning does not depend
    on this build. Revalidate this adapter before enabling it for a new wheel.
    """
    import hyper_multicore
    from hyper_multicore import MegaMoeExperts

    build = json.loads(files(hyper_multicore).joinpath("build_info.json").read_text())
    if build.get("build_commit") != _ACTIVATION_BUILD:
        raise RuntimeError(
            f"activation_lanes requires validated HyperMulticore build {_ACTIVATION_BUILD}; "
            f"found {build.get('build_commit')!r}. Remove activation_lanes to use public tuning only."
        )

    from hyper_multicore.modules.mega_moe.backends.bf16 import backend
    from hyper_multicore.modules.mega_moe.backends.bf16.backward import graph as backward_graph
    from hyper_multicore.modules.mega_moe.backends.bf16.forward import graph as forward_graph
    from hyper_multicore.modules.mega_moe.backends.bf16.resources import BF16Resources

    @contextmanager
    def activation_planning(resources):
        if resources.spec.architecture != 3510:
            raise ValueError("activation_lanes is validated only for Ascend A5 (arch35) BF16.")
        original_forward = forward_graph.build_activation_node
        original_backward = backward_graph.build_activation_node

        def override(original):
            def build_node(*args, **kwargs):
                node = original(*args, **kwargs)
                # Keep 128-row tiles. Each lane visits lane, lane + lanes, ...
                # up to the actual expert rows; this does not truncate tokens.
                node.compact_lanes = lanes
                node.split_spec.task_num_fn = lambda topology: topology.single_rank_expert_num * lanes
                return node

            return build_node

        # Temporarily replace module-level factories during VeOmni's serialized
        # plan construction. Restore them even if construction fails; the
        # replacement itself is not an instance-local upstream hook.
        forward_graph.build_activation_node = override(original_forward)
        backward_graph.build_activation_node = override(original_backward)
        try:
            yield
        finally:
            forward_graph.build_activation_node = original_forward
            backward_graph.build_activation_node = original_backward

    class ActivationResources(BF16Resources):
        def _initial_plan(self, *args, **kwargs):
            with activation_planning(self):
                return super()._initial_plan(*args, **kwargs)

        def plan_for_tokens(self, *args, **kwargs):
            # Covers new token buckets, capacity growth and backward dW plans.
            with activation_planning(self):
                return super().plan_for_tokens(*args, **kwargs)

    activation_backend = SimpleNamespace(Resources=ActivationResources, forward=backend.forward)

    class ActivationMegaMoeExperts(MegaMoeExperts):
        @property
        def _backend(self):
            return activation_backend

    return ActivationMegaMoeExperts
