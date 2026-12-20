# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Overlap CPU AdamW moment transfers and expert updates with vision work."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from ..utils import logging
from ..utils.device import create_stream, get_current_stream, get_device_id, set_device, switch_to_specified_stream
from .swap_adamw import SwapAdamW


logger = logging.get_logger(__name__)


@dataclass
class _Block:
    optimizer: SwapAdamW
    layer: int
    params: list[Tensor]
    group: dict
    size: int = 0
    ready: Any = None


def _blocks(optimizer: SwapAdamW, params, layer: int):
    """Partition within one layer and one parameter group, preserving local shard sizes."""
    result = []
    block = None
    group = None
    for p in params:
        if not p.requires_grad:
            continue
        size = optimizer._param_bytes[p]
        if block is None or group is not optimizer._group_by_param[p] or block.size + size > optimizer.chunk_bytes:
            group = optimizer._group_by_param[p]
            block = _Block(optimizer, layer, [], group)
            result.append(block)
        block.params.append(p)
        block.size += size
    return result


class AdamWOverlap:
    """Run a bounded moment window on a single submission thread.

    Only copies of existing host moments can start before clipping. The worker
    owns gradient consumption and clearing. A layer's weights are ready once
    its last update finishes, independently of its pending host writes.
    """

    def __init__(self, optimizers: dict[str, SwapAdamW], layers: nn.ModuleList, fraction: float):
        if set(optimizers) != {"non_extra_parallel", "ep"} or not all(
            isinstance(opt, SwapAdamW) and opt._use_streams for opt in optimizers.values()
        ):
            raise ValueError("AdamW overlap requires CPU-offloaded AdamW with EP and frozen PLE tables.")
        self._optimizers = tuple(optimizers.values())
        dense, experts = optimizers["non_extra_parallel"], optimizers["ep"]
        self.blocks = _blocks(dense, dense._group_by_param, -1)
        remaining = dict.fromkeys(p for p in experts._group_by_param if p.requires_grad)
        for index, layer in enumerate(layers):
            params = [p for p in layer.parameters() if p in remaining]
            for p in params:
                del remaining[p]
            self.blocks.extend(_blocks(experts, params, index))
        if remaining or not self.blocks or self.blocks[0].layer != -1 or self.blocks[-1].layer == -1:
            raise ValueError("AdamW overlap requires non-expert parameters and decoder-owned EP parameters.")
        self.total_bytes = sum(block.size for block in self.blocks)
        self._target = int(self.total_bytes * fraction)
        self._largest = max(block.size for block in self.blocks)
        self._in = dense._in_stream
        self._out = dense._out_stream
        self._compute = create_stream()
        self._worker = ThreadPoolExecutor(max_workers=1, initializer=set_device, initargs=(get_device_id(),))
        self._handles = []
        self._gates: dict[int, Future] = {}
        self._job = None
        self._copies = None
        self._pending = deque()
        self._resident = self._next = 0
        self._logged = False

    def install_fsdp_guards(self, model: nn.Module, layers: nn.ModuleList):
        """Guard both direct unshard and the earlier block that issues explicit FSDP2 prefetch."""
        targets = {}
        for i, layer in enumerate(layers):
            modules = getattr(layer, "_fsdp_modules", None)
            if not modules:
                raise ValueError("AdamW overlap requires FSDP2 wrapping of each decoder layer.")
            for module in modules:
                targets[module._get_fsdp_state()] = i
        for module in model.modules():
            if not hasattr(module, "_get_fsdp_state"):
                continue
            state = module._get_fsdp_state()
            reads = (state, *state._states_to_forward_prefetch)
            for index in sorted({targets[target] for target in reads if target in targets}):
                self._handles.append(
                    module.register_forward_pre_hook(lambda _m, _inputs, i=index: self.wait_layer(i), prepend=True)
                )

    def arm_vision(self, visual: nn.Module):
        """Attach only during the last microbatch. Qwen4-Exp passes real pixels positionally."""

        def arm(_module, inputs, output):
            # dummy_forward calls visual(hidden_states=...) with no positional pixels.
            if inputs and output.pooler_output.requires_grad:
                output.pooler_output.register_hook(self._on_vision_grad)

        return visual.register_forward_hook(arm)

    def _on_vision_grad(self, _grad):
        if self._copies is None:
            self.finish()
            self._copies = self._worker.submit(self._prefetch, True)

    def before_clip(self):
        """Use any extra space freed by backward, also handling text-only batches."""
        if self._copies is None:
            self.finish()
        self._copies = self._worker.submit(self._prefetch, False, self._copies)

    @torch.no_grad()
    def _prefetch(self, early: bool, previous=None):
        if previous is not None:
            previous.result()
        opt = self.blocks[0].optimizer
        # Include allocations already charged to this window in the free-space estimate.
        available = int((opt._device_free_bytes() + self._resident) * opt.device_memory_fraction)
        self._budget = max(self._resident, min(available, self._target))
        if early:
            self._fill(self._budget)
            return
        if self._largest > max(available, self._resident):
            raise RuntimeError("AdamW block exceeds the device budget. Increase state_offload_device_memory_fraction.")
        # A small prefetch request must still allow one complete block during the update.
        self._budget = max(self._budget, self._largest)
        if not self._logged:
            logger.info_rank0(
                f"AdamW moments per rank: {self.total_bytes / 2**30:.3f} GiB, "
                f"prefetched in vision backward: {self._resident / 2**30:.3f} GiB, "
                f"update window: {self._budget / 2**30:.3f} GiB."
            )
            self._logged = True
        self._fill(self._budget)

    def _fill(self, limit: int):
        with switch_to_specified_stream(self._in):
            while self._next < len(self.blocks):
                block = self.blocks[self._next]
                if self._resident + block.size > limit:
                    break
                for p in block.params:
                    block.optimizer._copy_in_param(p)
                block.ready = self._in.record_event()
                self._next += 1
                self._resident += block.size

    def _retire(self):
        event, block, grads = self._pending.popleft()
        event.synchronize()
        for p in block.params:
            for tensor in block.optimizer._device_states[p].values():
                tensor.untyped_storage().resize_(0)
        self._resident -= block.size
        del grads

    def step_and_zero_grad(self):
        """Submit this step with its original learning rates and clipped gradients."""
        if self._copies is None:
            raise RuntimeError("Call before_clip before submitting AdamW updates.")
        # Check submission errors before waiting on a layer gate. The copies
        # themselves remain asynchronous and have per-block device events.
        clipped = get_current_stream().record_event()
        self._copies.result()
        groups = {id(g): dict(g) for opt in self._optimizers for g in opt.param_groups}
        self._gates = {i: Future() for i in {block.layer for block in self.blocks}}
        self._job = self._worker.submit(self._update, clipped, groups)
        self._copies = None
        self.wait_layer(-1)
        # LambdaLR normally sets this marker through its wrapper around each
        # leaf's synchronous step(). Both leaves have been submitted here.
        for opt in self._optimizers:
            opt._opt_called = True

    @torch.no_grad()
    def _update(self, clipped, groups):
        try:
            with switch_to_specified_stream(self._compute):
                self._compute.wait_event(clipped)
                for index, block in enumerate(self.blocks):
                    while self._pending and (self._pending[0][0].query() or self._next <= index):
                        self._retire()
                        self._fill(self._budget)
                    self._compute.wait_event(block.ready)
                    active = [p for p in block.params if p.grad is not None]
                    if active:
                        block.optimizer._update_chunk(active, groups[id(block.group)])
                    updated = self._compute.record_event()
                    # Hold the gradients across zero_grad until the device has consumed them.
                    grads = [p.grad for p in active]
                    for p in active:
                        p.grad = None
                    with switch_to_specified_stream(self._out):
                        self._out.wait_event(updated)
                        for p in active:
                            block.optimizer._copy_out_param(p)
                        self._pending.append((self._out.record_event(), block, grads))
                    block.ready = None
                    if index + 1 == len(self.blocks) or self.blocks[index + 1].layer != block.layer:
                        self._gates[block.layer].set_result(updated)
            while self._pending:
                self._retire()
            self._next = 0
        except BaseException as exc:
            for gate in list(self._gates.values()):
                if not gate.done():
                    gate.set_exception(exc)
            raise

    def wait_layer(self, layer: int):
        gate = self._gates.get(layer)
        if gate is not None:
            gate.result().synchronize()
            del self._gates[layer]

    def finish(self):
        """Drain all device updates and host writes before checkpointing or reuse."""
        if self._job is not None:
            self._job.result()
            self._job = None
            self._gates.clear()

    def close(self):
        try:
            self.finish()
        finally:
            self._worker.shutdown(wait=True)
            for handle in self._handles:
                handle.remove()
            if self._copies is not None or self._next:
                # Backward or clipping failed after some copies were submitted.
                for stream in (self._in, self._compute, self._out):
                    stream.synchronize()
                for block in self.blocks:
                    for p in block.params:
                        for tensor in block.optimizer._device_states[p].values():
                            tensor.untyped_storage().resize_(0)
                self._pending.clear()
