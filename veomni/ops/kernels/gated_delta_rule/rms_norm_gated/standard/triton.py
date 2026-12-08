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

"""Fused RMSNorm and gate for Triton-Ascend."""

from __future__ import annotations

from torch import Tensor


def wrapper(
    x: Tensor,
    gate: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    eps: float = 1e-6,
    activation: str | None = "silu",
) -> Tensor:
    """Fuse RMSNorm with a SiLU or sigmoid gate, including all input gradients."""
    from ...optional import optional_tensor

    if optional_tensor(bias) is not None:
        raise ValueError("rms_norm_gated does not use a norm bias")
    if activation not in {None, "silu", "swish", "sigmoid"}:
        raise ValueError(f"unsupported rms_norm_gated activation: {activation!r}")

    from ...vendor.triton.rmsnorm_gated import rmsnorm_gated

    return rmsnorm_gated(x, gate, weight, eps=eps, activation="sigmoid" if activation == "sigmoid" else "silu")
