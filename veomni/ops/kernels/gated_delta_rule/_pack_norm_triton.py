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

"""Head-major QKV packing and Q/K normalization for Ascend 950."""

import torch
import triton
import triton.language as tl

from .vendor.triton.utils import get_vector_num


# One vector program processes a tile of a single head at a time.
_ROWS = 128
_DIM = 128


@triton.jit
def _pack_norm(X, Y, Inv, T, B, K: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    # Order by head within each token tile to read neighboring sections of X.
    for tile in range(tl.program_id(0), B * H * tl.cdiv(T, BT), tl.num_programs(0)):
        h = tile % H
        b = tile // H % B
        t = tile // (B * H) * BT
        src = tl.make_block_ptr(X + (b * T * H + h) * D, (T, D), (H * D, 1), (t, 0), (BT, D), (1, 0))
        x = tl.load(src, boundary_check=(0,), padding_option="zero")
        # Store [Q batches | K batches | V batches] so each view is contiguous.
        if h < 2 * K:
            i = (h // K * B + b) * K + h % K
            f = x.to(tl.float32)
            inv = 1.0 / tl.sqrt(tl.sum(f * f, 1) + 1e-6)
            r = tl.make_block_ptr(Inv + i * T, (T,), (1,), (t,), (BT,), (0,))
            tl.store(r, inv, boundary_check=(0,))
            x = (f * inv[:, None]).to(tl.bfloat16)
        else:
            i = 2 * K * B + b * (H - 2 * K) + h - 2 * K
        dst = tl.make_block_ptr(Y + i * T * D, (T, D), (D, 1), (t, 0), (BT, D), (1, 0))
        tl.store(dst, x, boundary_check=(0,))


@triton.jit
def _norm_grad(Y, Inv, DY, i, T, t, D: tl.constexpr, BT: tl.constexpr):
    p = tl.make_block_ptr(Y + i * T * D, (T, D), (D, 1), (t, 0), (BT, D), (1, 0))
    r = tl.make_block_ptr(Inv + i * T, (T,), (1,), (t,), (BT,), (0,))
    g = tl.make_block_ptr(DY + i * T * D, (T, D), (D, 1), (t, 0), (BT, D), (1, 0))
    y = tl.load(p, boundary_check=(0,), padding_option="zero").to(tl.float32)
    inv = tl.load(r, boundary_check=(0,), padding_option="zero")
    dy = tl.load(g, boundary_check=(0,), padding_option="zero").to(tl.float32)
    # Match the operation order of the vendored L2Norm backward.
    dx = dy * inv[:, None] - tl.sum(dy * y, 1)[:, None] * y * inv[:, None]
    return dx.to(tl.bfloat16)


@triton.jit
def _unpack_grad(
    Q, Kt, IQ, IK, DQ, DK, DV, DX, T, B, K: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr
):
    for tile in range(tl.program_id(0), B * H * tl.cdiv(T, BT), tl.num_programs(0)):
        h = tile % H
        b = tile // H % B
        t = tile // (B * H) * BT
        if h < K:
            dx = _norm_grad(Q, IQ, DQ, b * K + h, T, t, D, BT)
        elif h < 2 * K:
            dx = _norm_grad(Kt, IK, DK, b * K + h - K, T, t, D, BT)
        else:
            i = b * (H - 2 * K) + h - 2 * K
            p = tl.make_block_ptr(DV + i * T * D, (T, D), (D, 1), (t, 0), (BT, D), (1, 0))
            dx = tl.load(p, boundary_check=(0,), padding_option="zero")
        dst = tl.make_block_ptr(DX + (b * T * H + h) * D, (T, D), (H * D, 1), (t, 0), (BT, D), (1, 0))
        tl.store(dst, dx, boundary_check=(0,))


def _grid(batch, tokens, heads):
    return (min(get_vector_num(), batch * heads * triton.cdiv(tokens, _ROWS)),)


def pack_norm(mix, key_heads, value_heads):
    """Write normalized Q/K, unmodified V and FP32 reciprocal norms directly in BHTD order."""
    batch, tokens, _ = mix.shape
    heads = 2 * key_heads + value_heads
    y = mix.new_empty((batch * heads, tokens, _DIM))
    inv = mix.new_empty((2, batch, key_heads, tokens), dtype=torch.float32)
    _pack_norm[_grid(batch, tokens, heads)](mix, y, inv, tokens, batch, key_heads, heads, _DIM, _ROWS)
    q, k, v = y.split((batch * key_heads, batch * key_heads, batch * value_heads))
    return (
        q.view(batch, key_heads, tokens, _DIM),
        k.view(batch, key_heads, tokens, _DIM),
        v.view(batch, value_heads, tokens, _DIM),
        inv[0],
        inv[1],
    )


def unpack_grad(q, k, iq, ik, dq, dk, dv):
    """Compute Q/K L2Norm gradients and scatter all heads directly into the convolution gradient."""
    batch, key_heads, tokens, _ = q.shape
    heads = 2 * key_heads + dv.shape[1]
    dx = q.new_empty((batch, tokens, heads * _DIM))
    _unpack_grad[_grid(batch, tokens, heads)](
        q, k, iq, ik, dq, dk, dv, dx, tokens, batch, key_heads, heads, _DIM, _ROWS
    )
    return dx
