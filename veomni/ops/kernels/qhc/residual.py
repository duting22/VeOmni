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

"""QHC residual writeback for attention and MLP outputs."""

import torch


_MIN_FUSED_ELEMENTS = 32 * 1024 * 1024


def eager(hidden_states, weights, residual):
    """Scale each hidden vector by its four weights and add to the residual."""
    return residual + (hidden_states.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def triton(hidden_states, weights, residual):
    """Use the Ascend 950 kernel for large contiguous four-way writebacks."""
    if (
        residual.numel() < _MIN_FUSED_ELEMENTS
        or weights.shape[-1] != 4
        or residual.shape[-1] != 4 * hidden_states.shape[-1]
        or hidden_states.shape[:-1] != weights.shape[:-1]
        or hidden_states.shape[:-1] != residual.shape[:-1]
        or hidden_states.device.type != "npu"
        or not (hidden_states.device == weights.device == residual.device)
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or not (hidden_states.dtype == weights.dtype == residual.dtype)
        or not (hidden_states.is_contiguous() and weights.is_contiguous() and residual.is_contiguous())
    ):
        return eager(hidden_states, weights, residual)

    from ._residual_triton import _ResidualWriteback

    return _ResidualWriteback.apply(hidden_states, weights, residual)
