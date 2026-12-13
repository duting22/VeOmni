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

"""Fused GDN convolution layout conversion and Q/K L2 normalization."""

import torch
from torch import Tensor

from ...registry import SavedState
from .._ascend950 import ascend950_device


def forward(mix: Tensor, *, key_heads: int, value_heads: int) -> tuple[tuple[Tensor, ...], SavedState]:
    """Return BTHD views backed by contiguous BHTD storage for the AscendC GDN."""
    if mix.ndim != 3 or mix.dtype != torch.bfloat16 or mix.numel() == 0:
        raise ValueError("GDN pack_norm requires nonempty BF16 [batch, tokens, channels] input.")
    if min(key_heads, value_heads) <= 0 or mix.shape[-1] != (2 * key_heads + value_heads) * 128:
        raise ValueError("GDN pack_norm requires Q/K/V head dimensions of 128.")
    from ._pack_norm_triton import pack_norm

    with ascend950_device(mix.device):
        q, k, v, iq, ik = pack_norm(mix.contiguous(), key_heads, value_heads)
    return (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)), SavedState((q, k, iq, ik))


def backward(grads: tuple[Tensor, ...], saved: SavedState) -> tuple[Tensor]:
    """Undo the view transposes and return one dense gradient to the convolution."""
    from ._pack_norm_triton import unpack_grad

    q, k, iq, ik = saved.tensors
    with ascend950_device(q.device):
        # The fla_npu backward already returns head-major storage.
        dq, dk, dv = (grad.transpose(1, 2).contiguous() for grad in grads)
        return (unpack_grad(q, k, iq, ik, dq, dk, dv),)
