# Copyright 2026 Huawei Technologies Co., Ltd.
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

"""Ascend 950 residual writeback kernels adapted from MindSpeed-MM."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.runtime import driver


@triton.jit(do_not_specialize=["T"])
def _addcmul_fwd_kernel(
    X, W, R, Y, T, H: tl.constexpr, C: tl.constexpr, BR: tl.constexpr, BH: tl.constexpr, BC: tl.constexpr
):
    rr = tl.arange(0, BR)
    hh = tl.arange(0, BH)
    cc = tl.arange(0, BC)
    NT: tl.constexpr = triton.cdiv(H, BH)
    for task in range(tl.program_id(0), tl.cdiv(T, BR) * NT, tl.num_programs(0)):
        row = ((task // NT) * BR + rr).to(tl.int64)
        col = (task % NT) * BH + hh
        x = tl.load(X + row[:, None] * H + col[None, :], (row[:, None] < T) & (col[None, :] < H), other=0).to(
            tl.float32
        )
        w = tl.load(W + row[:, None] * C + cc[None, :], (row[:, None] < T) & (cc[None, :] < C), other=0).to(tl.float32)
        off = row[:, None, None] * (C * H) + cc[None, :, None] * H + col[None, None, :]
        mask = (row[:, None, None] < T) & (cc[None, :, None] < C) & (col[None, None, :] < H)
        r = tl.load(R + off, mask, other=0).to(tl.float32)
        p = x[:, None, :] * w[:, :, None]
        p = p.to(X.dtype.element_ty).to(tl.float32)
        tl.store(Y + off, r + p, mask)


@triton.jit(do_not_specialize=["T"])
def _addcmul_bwd_kernel(X, W, G, DX, P, T, H: tl.constexpr, C: tl.constexpr, BR: tl.constexpr, BH: tl.constexpr):
    rr = tl.arange(0, BR)
    hh = tl.arange(0, BH)
    BC: tl.constexpr = triton.next_power_of_2(C)
    cc = tl.arange(0, BC)
    NT: tl.constexpr = triton.cdiv(H, BH)
    for task in range(tl.program_id(0), tl.cdiv(T, BR) * NT, tl.num_programs(0)):
        row = ((task // NT) * BR + rr).to(tl.int64)
        tile = task % NT
        col = tile * BH + hh
        mask = (row[:, None] < T) & (col[None, :] < H)
        weights = tl.load(W + row[:, None] * C + cc[None, :], (row[:, None] < T) & (cc[None, :] < C), other=0).to(
            tl.float32
        )
        x = tl.load(X + row[:, None] * H + col[None, :], mask, other=0).to(tl.float32)
        dx = tl.full((BR, BH), 0, tl.float32)
        for c in tl.static_range(C):
            w = tl.gather(weights, tl.full((BR, 1), c, tl.int32), axis=1).reshape((BR,))
            g = tl.load(G + row[:, None] * C * H + c * H + col[None, :], mask, other=0).to(tl.float32)
            # Native autograd materializes each product in the input dtype.
            dx += (g * w[:, None]).to(X.dtype.element_ty).to(tl.float32)
            pw = (g * x).to(X.dtype.element_ty).to(tl.float32)
            tl.store(P + (row * C + c) * NT + tile, tl.sum(pw, axis=1), row < T)
        tl.store(DX + row[:, None] * H + col[None, :], dx, mask)


@triton.jit(do_not_specialize=["N"])
def _addcmul_dw_reduce_kernel(P, DW, N, NT: tl.constexpr, B: tl.constexpr, BT: tl.constexpr):
    rr = tl.arange(0, B)
    tt = tl.arange(0, BT)
    for start in range(tl.program_id(0) * B, N, tl.num_programs(0) * B):
        row = (start + rr).to(tl.int64)
        accum = tl.full((B, BT), 0, tl.float32)
        for tile in range(triton.cdiv(NT, BT)):
            part = tile * BT + tt
            p = tl.load(P + row[:, None] * NT + part[None, :], (row[:, None] < N) & (part[None, :] < NT), other=0)
            accum += p
        tl.store(DW + row, tl.sum(accum, axis=1), row < N)


@lru_cache(maxsize=None)
def _vector_cores(index):
    """Read the vector-core count for this device."""
    return driver.active.utils.get_device_properties(index)["num_vectorcore"]


_LAUNCH = {"num_stages": 2, "multibuffer": True, "enable_fp_fusion": False, "compile_mode": "simd"}


class _ResidualWriteback(torch.autograd.Function):
    """Keep the hidden states and four weights for the first-order backward."""

    @staticmethod
    def forward(ctx, x, w, residual):
        """Round the product to the input dtype before adding the residual."""
        ctx.save_for_backward(x, w)
        hidden, channels = x.shape[-1], w.shape[-1]
        rows = x.numel() // hidden
        block_h = min(512, triton.next_power_of_2(hidden))
        result = torch.empty_like(residual)
        with torch.npu.device(x.device):
            grid = min(_vector_cores(x.device.index), triton.cdiv(rows, 16) * triton.cdiv(hidden, block_h))
            _addcmul_fwd_kernel[(grid,)](
                x, w, residual, result, rows, hidden, channels, 16, block_h, channels, **_LAUNCH
            )
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        """Reduce along channels for dX and along the hidden dimension for dW."""
        x, w = ctx.saved_tensors
        hidden, channels = x.shape[-1], w.shape[-1]
        if not grad.is_contiguous():
            grouped = grad.unflatten(-1, (channels, hidden))
            return (grouped * w.unsqueeze(-1)).sum(-2), (grouped * x.unsqueeze(-2)).sum(-1), grad

        rows = x.numel() // hidden
        block_h = min(256, triton.next_power_of_2(hidden))
        tiles = triton.cdiv(hidden, block_h)
        dx, dw = torch.empty_like(x), torch.empty_like(w)
        partial = torch.empty((w.numel(), tiles), dtype=torch.float32, device=x.device)
        with torch.npu.device(x.device):
            cores = _vector_cores(x.device.index)
            grid = min(2 * cores, triton.cdiv(rows, 16) * tiles)
            _addcmul_bwd_kernel[(grid,)](x, w, grad, dx, partial, rows, hidden, channels, 16, block_h, **_LAUNCH)
            grid = min(cores, triton.cdiv(w.numel(), 256))
            _addcmul_dw_reduce_kernel[(grid,)](
                partial, dw, w.numel(), tiles, 256, min(64, triton.next_power_of_2(tiles)), **_LAUNCH
            )
        return dx, dw, grad
