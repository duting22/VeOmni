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

"""Numerical contracts for the Ascend 950 Qwen4-Exp training kernels."""

from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F

from veomni.ops import resolve_op
from veomni.ops.kernels._ascend950 import Ascend950KernelRequirement
from veomni.ops.kernels.qhc import residual
from veomni.ops.kernels.rope.full import torch_npu as vision_rope
from veomni.utils.device import IS_NPU_AVAILABLE


pytestmark = pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Requires Ascend")


@pytest.fixture(autouse=True)
def _ascend950():
    if not Ascend950KernelRequirement().matches():
        pytest.skip("Requires Ascend 950")
    torch.manual_seed(42)


def _bf16(*shape):
    return torch.randn(*shape, device="npu", dtype=torch.bfloat16)


def _compare(reference, candidate, inputs, *, tolerance=0.01):
    """Compare each output and each vector-Jacobian product with identical upstream gradients."""
    args = tuple(x.detach().requires_grad_() for x in inputs)
    expected = reference(*args)
    actual = candidate(*args)
    if isinstance(expected, torch.Tensor):
        expected, actual = (expected,), (actual,)
    gradients = tuple(torch.randn_like(y) for y in expected)
    expected_grads = torch.autograd.grad(expected, args, gradients)
    actual_grads = torch.autograd.grad(actual, args, gradients)
    for kind, values, refs in (("output", actual, expected), ("gradient", actual_grads, expected_grads)):
        for index, (value, ref) in enumerate(zip(values, refs, strict=True)):
            assert value.shape == ref.shape and value.dtype == ref.dtype
            error = torch.linalg.vector_norm(value.float() - ref.float())
            norm = torch.linalg.vector_norm(ref.float())
            assert error <= tolerance * norm + 1e-6, f"{kind} {index}: error={error}, reference norm={norm}"


@pytest.mark.parametrize("variant", ["gated", "mixer"])
def test_qhc_mixing(variant):
    pytest.importorskip("cann_ops_transformer_qhc_trial")
    args = [_bf16(1, 128, 4096), _bf16(4096) * 0.1, _bf16(128, 4096) / 64, _bf16(4096, 128) / 12]
    if variant == "gated":
        args.append(_bf16(4, 4096) / 64)
    eager = resolve_op("qhc", variant, "eager").wrapper
    fused = resolve_op("qhc", variant, "ascendc").wrapper
    _compare(
        lambda *xs: eager(*xs, hc_count=4, eps=1e-6),
        lambda *xs: fused(*xs, hc_count=4, eps=1e-6),
        args,
        tolerance=0.02,
    )


@pytest.mark.parametrize("tokens,width,fused", [(3, 128, False), (4096, 2048, True)], ids=["small", "threshold"])
def test_residual_writeback(tokens, width, fused):
    if fused:
        pytest.importorskip("triton")
    args = (_bf16(tokens, width), _bf16(tokens, 4), _bf16(tokens, 4 * width))
    reference = residual.eager
    with patch.object(residual, "eager", wraps=reference) as fallback:
        _compare(reference, residual.triton, args)
        assert fallback.called == (not fused)


def test_grouped_offset_norm():
    pytest.importorskip("triton")
    op = resolve_op("rms_norm", "offset", "triton").wrapper

    def reference(x, weight):
        groups = x.float().unflatten(-1, (4, 2560))
        norm = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + 1e-6)
        return (norm.flatten(-2) * (1 + weight.float())).to(x.dtype)

    x = _bf16(1, 129, 10240)
    x[..., :2560] *= 0.125
    _compare(reference, lambda x, w: op(x, w, eps=1e-6, group_size=2560), (x, _bf16(10240)))


@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
def test_gdn_gated_norm(activation):
    pytest.importorskip("triton")
    op = resolve_op("rms_norm_gated", "standard", "triton").wrapper

    def reference(x, gate, weight):
        norm = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        scaled = (norm * weight.float()).to(x.dtype)
        act = torch.sigmoid if activation == "sigmoid" else F.silu
        return (scaled.float() * act(gate.float())).to(x.dtype)

    _compare(reference, lambda *xs: op(*xs, activation=activation), (_bf16(513, 128), _bf16(513, 128), _bf16(128)))


@pytest.mark.parametrize("native_available", [True, False])
def test_vision_rope_fused_backward(monkeypatch, native_available):
    """Exercise non-aligned head width and reject a silent eager fallback."""
    eager = resolve_op("rope", "full", "eager").wrapper
    fused = resolve_op("rope", "full", "torch_npu").wrapper
    phase = torch.randn(257, 36, device="npu").repeat(1, 2)
    tables = phase.cos().bfloat16(), phase.sin().bfloat16()
    native = None
    if native_available:
        pytest.importorskip("cann_ops_transformer")
        grad_op = vision_rope._vision_grad_op(phase.device)
        assert grad_op is not None
        native = Mock(wraps=grad_op)
    monkeypatch.setattr(vision_rope, "_vision_grad_op", lambda device: native)
    _compare(
        lambda q, k: eager(q, k, *tables), lambda q, k: fused(q, k, *tables), (_bf16(257, 16, 72), _bf16(257, 16, 72))
    )
    if native_available:
        native.assert_called_once()


@pytest.mark.parametrize("activation", [None, "silu"])
def test_gdn_packed_causal_convolution(activation):
    pytest.importorskip("fla_npu.ops.ascendc")
    op = resolve_op("causal_conv1d", "standard", "fla_npu").wrapper
    bounds = torch.tensor([0, 3, 3, 68, 129], device="npu", dtype=torch.int32)

    def reference(x, w, bias):
        parts = []
        for segment in x.split([3, 65, 61], dim=1):
            data = F.pad(segment.float().transpose(1, 2), (3, 0))
            out = F.conv1d(data, w.float()[:, None], bias.float(), groups=w.size(0)).transpose(1, 2)
            parts.append(F.silu(out) if activation else out)
        return torch.cat(parts, dim=1).to(x.dtype)

    _compare(
        reference,
        lambda x, w, b: op(x, w, b, bounds, activation=activation),
        (_bf16(1, 129, 512), _bf16(512, 4), _bf16(512)),
    )


def test_gdn_pack_norm_and_unpack_tail():
    pytest.importorskip("triton")
    op = resolve_op("gdn_pack_norm", "standard", "triton").wrapper

    def reference(x):
        q, k, v = (part.unflatten(-1, (-1, 128)) for part in x.split([2048, 2048, 6144], -1))

        def normalize(z):
            return (z.float() * torch.rsqrt(z.float().square().sum(-1, keepdim=True) + 1e-6)).to(z.dtype)

        return normalize(q), normalize(k), v

    def packed(x):
        result = op(x, key_heads=16, value_heads=48)
        assert all(part.transpose(1, 2).is_contiguous() for part in result)
        return result

    _compare(reference, packed, (_bf16(2, 129, 10240),))


def test_gdn_grouped_heads_match_explicit_repetition():
    pytest.importorskip("fla_npu.ops.ascendc")
    op = resolve_op("chunk_gated_delta_rule", "standard", "fla_npu").wrapper
    bounds = torch.tensor([0, 65, 192], device="npu", dtype=torch.int32)

    def grouped(q, k, v, g, beta):
        return op(q, k, v, g, beta, cu_seqlens=bounds, use_qk_l2norm_in_kernel=True)[0]

    def expanded(q, k, *args):
        return grouped(q.repeat_interleave(3, 2), k.repeat_interleave(3, 2), *args)

    args = (
        _bf16(1, 192, 16, 128),
        _bf16(1, 192, 16, 128),
        _bf16(1, 192, 48, 128),
        -torch.rand(1, 192, 48, device="npu"),
        _bf16(1, 192, 48).sigmoid(),
    )
    _compare(expanded, grouped, args)
