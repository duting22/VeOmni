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

"""AscendC depthwise causal convolution for the GDN pre-mixer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .....registry import SavedState
from ...optional import optional_tensor, unused_like
from ...packed_metadata import ConvSequenceLayout


@dataclass(frozen=True)
class _Meta:
    """Per-forward document offsets and the activation to differentiate."""

    layout: ConvSequenceLayout
    activation_mode: int


def _sequence_bounds(x: Tensor, cu_seqlens: Tensor | None) -> list[int]:
    """Build the host offsets for TND, including a reset between dense batch rows."""
    batch, length, _ = x.shape
    if batch == 0 or length == 0:
        raise ValueError("AscendC causal conv1d requires nonempty input sequences.")
    if cu_seqlens is None:
        return list(range(0, (batch + 1) * length, length))
    if batch != 1 or cu_seqlens.ndim != 1:
        raise ValueError("Packed causal conv1d expects x[1,T,D] and one-dimensional cu_seqlens.")
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("cu_seqlens must contain int32 or int64 offsets.")
    bounds = cu_seqlens.tolist()
    if bounds[0] != 0 or bounds[-1] != length or any(a > b for a, b in zip(bounds, bounds[1:])):
        raise ValueError("cu_seqlens must contain nondecreasing offsets from 0 through the packed length.")
    # Empty documents own no tokens and need no native convolution state.
    return [0, *(b for a, b in zip(bounds, bounds[1:]) if b > a)]


def _convolve(
    x: Tensor, weight: Tensor, bias: Tensor | None, layout: ConvSequenceLayout, activation_mode: int
) -> Tensor:
    from fla_npu.ops.ascendc import npu_causal_conv1d

    width, channels = weight.shape
    return npu_causal_conv1d(
        x=x,
        weight=weight,
        bias=bias,
        conv_states=x.new_zeros((len(layout.cache_indices), width - 1, channels)),
        query_start_loc=layout.bounds,
        cache_indices=layout.cache_indices,
        initial_state_mode=layout.initial_state_mode,
        activation_mode=activation_mode,
    )


def forward(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    *,
    activation: str | None = "silu",
    seq_idx: Tensor | None = None,
    backend: str | None = None,
    packed_layout: ConvSequenceLayout | None = None,
) -> tuple[Tensor, SavedState]:
    """Map [B,T,D] and depthwise [D,W] weights to the native packed layout."""
    del seq_idx, backend
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported AscendC causal conv1d activation: {activation!r}")
    if x.ndim != 3 or weight.ndim != 2 or x.size(-1) != weight.size(0):
        raise ValueError("AscendC causal conv1d expects x[B,T,D] and weight[D,W].")

    if packed_layout is None:
        packed_layout = ConvSequenceLayout.from_bounds(_sequence_bounds(x, optional_tensor(cu_seqlens)))
    activation_mode = int(activation is not None)
    x = x.contiguous()
    weight_wd = weight.T.contiguous()
    bias = optional_tensor(bias)
    if bias is not None:
        bias = bias.contiguous()
    out = _convolve(x.flatten(0, 1), weight_wd, bias, packed_layout, activation_mode)
    tensors = (x, weight_wd, bias if bias is not None else unused_like(weight))
    return out.view_as(x), SavedState(tensors, _Meta(packed_layout, activation_mode))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor | None, ...]:
    """Return gradients in the caller's batch and weight layouts."""
    from fla_npu.ops.ascendc import npu_causal_conv1d_bwd

    x, weight_wd, bias = saved.tensors
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    flat_x = x.flatten(0, 1)
    bias = optional_tensor(bias)
    # The native SiLU backward expects the convolution result before activation.
    preact = _convolve(flat_x, weight_wd, bias, meta.layout, 0) if meta.activation_mode else None
    dx, dw, db, _ = npu_causal_conv1d_bwd(
        x=flat_x,
        y=preact,
        weight=weight_wd,
        dy=grad_output.contiguous().view_as(flat_x),
        query_start_loc=meta.layout.bounds,
        activation=meta.activation_mode,
        input_layout="TND",
    )
    return dx.view_as(x), dw.T.contiguous(), db if bias is not None else None, None
