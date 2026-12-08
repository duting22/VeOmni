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

"""Schedule the shared expert at HyperMulticore's dynamic route readback."""

from functools import lru_cache

import torch
from torch.overrides import TorchFunctionMode

from .....distributed.parallel_state import get_parallel_state
from .....utils.device import create_stream, get_current_stream, switch_to_specified_stream


@lru_cache(maxsize=None)
def _shared_stream(device):
    return create_stream(device)


class _RouteReadback(TorchFunctionMode):
    """Intercept the integer route table's tolist only inside this expert invocation."""

    def __init__(self, block, hidden):
        super().__init__()
        self.block = block
        self.hidden = hidden
        self.grad_enabled = torch.is_grad_enabled()
        ep = get_parallel_state().ep_size
        # HyperMulticore reads a seven-column summary or, for small EP groups, the full wire table.
        self.shapes = ((ep, 7), (ep, 3 + block.gate.num_experts))
        self.stream = None
        self.output = None

    def compute_shared(self):
        shared = self.block.shared_expert(self.hidden)
        return torch.sigmoid(self.block.shared_expert_gate(self.hidden)) * shared

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.tolist and self.stream is None:
            table = args[0]
            if (
                table.device == self.hidden.device
                and table.dtype in (torch.int32, torch.int64)
                and table.shape in self.shapes
            ):
                return self.read_and_launch(table)
        return func(*args, **(kwargs or {}))

    def read_and_launch(self, table):
        main = get_current_stream(table.device)
        self.stream = _shared_stream(table.device)
        self.stream.wait_stream(main)
        # Start the original D2H before spending host time submitting the shared GEMMs.
        rows = torch.empty_like(table, device="cpu", pin_memory=True)
        rows.copy_(table, non_blocking=True)
        copied = main.record_event()
        # HyperMulticore prepares routes under no_grad. Restore the enclosing model's grad mode.
        with switch_to_specified_stream(self.stream), torch.set_grad_enabled(self.grad_enabled):
            self.output = self.compute_shared()
        # The addition consumes this side-stream allocation on the routed stream.
        self.output.record_stream(main)
        copied.synchronize()
        return rows.tolist()


def overlap_shared_expert(block, hidden, ids, weights):
    readback = _RouteReadback(block, hidden)
    try:
        with readback:
            routed = block.experts(hidden, ids, weights)
    finally:
        # Join before consuming the output or allowing checkpoint early-stop/FSDP to release weights.
        if readback.stream is not None:
            get_current_stream(hidden.device).wait_stream(readback.stream)
    shared = readback.output if readback.stream is not None else readback.compute_shared()
    return routed, shared
