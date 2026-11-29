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

"""Ascend 950 QHC adapter for the CANN TextGatedResidual operator pair."""

from __future__ import annotations

from functools import cache

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from .._ascend950 import ascend950_device
from ._common import validate_inputs


@cache
def _binding():
    from cann_ops_transformer_qhc_trial.ops.mhc.text_gated_residual.text_gated_residual import (
        _run_text_gated_residual,
        _text_gated_residual_backward,
    )

    return _run_text_gated_residual, _text_gated_residual_backward


def _validate_dimensions(groups: int, hidden: int, rank: int, *, training: bool) -> None:
    if not (
        2 <= groups <= 10 and 256 <= hidden <= 4096 and hidden % 256 == 0 and 64 <= rank <= 896 and rank % 64 == 0
    ):
        raise ValueError(
            "Ascend C QHC requires 2 <= hc_count <= 10, hidden size 256..4096 in multiples of 256, "
            f"and rank 64..896 in multiples of 64; got hc_count={groups}, hidden size={hidden}, rank={rank}."
        )
    if training:
        # CANN's Ascend 950 backward tiling limits, in element counts.
        limit = 62448 - 16 * ((groups + 7) // 8)
        if rank > 640 or max(13 * hidden, 3 * hidden + 8 * rank, 7 * hidden + 6 * rank) > limit:
            raise ValueError(
                f"Ascend C QHC backward does not support hc_count={groups}, hidden size={hidden}, rank={rank}."
            )


class _AscendCQHC(torch.autograd.Function):
    """Manage the CANN caches and preserve unused-output gradients."""

    @staticmethod
    def forward(ctx, x, gamma, down, up, gate, groups, eps):
        """Launch CANN forward and save its three backward caches."""
        forward, _ = _binding()
        mixed, inject, inv_rms, down_pre, up_pre = forward(x, down, up, gate, gamma, groups, eps, True)
        inject = inject if gate is not None else None
        ctx.save_for_backward(x, gamma, down, up, gate, inject, inv_rms, down_pre, up_pre)
        ctx.groups = groups
        ctx.set_materialize_grads(False)
        return mixed, inject

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_mixed, grad_inject=None):
        """Launch CANN backward and return None for unused branch parameters."""
        x, gamma, down, up, gate, inject, inv_rms, down_pre, up_pre = ctx.saved_tensors
        has_mixed_grad = grad_mixed is not None
        has_inject_grad = grad_inject is not None
        if not has_mixed_grad and not has_inject_grad:
            return (None,) * 7

        _, backward = _binding()
        with ascend950_device(x.device):
            if not has_mixed_grad:
                grad_mixed = x.new_zeros((*x.shape[:-1], x.shape[-1] // ctx.groups))
            if gate is not None and not has_inject_grad:
                grad_inject = torch.zeros_like(inject)
            dx, ddown, dup, dgate, dgamma = backward(
                grad_mixed, grad_inject, x, down, up, gate, gamma, inv_rms, inject, down_pre, up_pre, ctx.groups
            )

        return (
            dx,
            dgamma,
            ddown if has_mixed_grad else None,
            dup if has_mixed_grad else None,
            dgate if has_inject_grad else None,
            None,
            None,
        )


def _qhc(x, norm_weight, down_weight, up_weight, injection_weight, hc_count, eps):
    hidden = validate_inputs(x, norm_weight, down_weight, up_weight, injection_weight, hc_count=hc_count, eps=eps)
    if x.dtype != torch.bfloat16 or norm_weight.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("Ascend C QHC requires BF16 input/projections and BF16/FP32 norm weight")
    inputs = (x, norm_weight, down_weight, up_weight, injection_weight)
    training = torch.is_grad_enabled() and any(tensor is not None and tensor.requires_grad for tensor in inputs)
    _validate_dimensions(hc_count, hidden, down_weight.shape[0], training=training)

    prefix = x.shape[:-1]
    width = x.shape[-1]
    with ascend950_device(x.device):
        # CANN uses [B, S, D]. QHC treats all leading axes as independent tokens.
        rows = x.reshape(1, x.numel() // width, width)
        gamma = norm_weight.float()
        if training:
            mixed, inject = _AscendCQHC.apply(rows, gamma, down_weight, up_weight, injection_weight, hc_count, eps)
        else:
            forward, _ = _binding()
            mixed, inject, *_ = forward(rows, down_weight, up_weight, injection_weight, gamma, hc_count, eps, False)

    if injection_weight is None:
        return mixed.reshape(*prefix, hidden)
    return mixed.reshape(*prefix, hidden), inject.reshape(*prefix, hc_count)


def gated(
    x: Tensor,
    norm_weight: Tensor,
    down_weight: Tensor,
    up_weight: Tensor,
    injection_weight: Tensor,
    *,
    hc_count: int,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Return mixed activations and injection weights using Ascend C QHC."""
    return _qhc(x, norm_weight, down_weight, up_weight, injection_weight, hc_count, eps)


def mixer(
    x: Tensor,
    norm_weight: Tensor,
    down_weight: Tensor,
    up_weight: Tensor,
    *,
    hc_count: int,
    eps: float,
) -> Tensor:
    """Return mixed activations using Ascend C QHC without injection."""
    return _qhc(x, norm_weight, down_weight, up_weight, None, hc_count, eps)
