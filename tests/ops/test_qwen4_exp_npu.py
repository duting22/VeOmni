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

import pytest
import torch

from veomni.ops import resolve_op
from veomni.ops.kernels._ascend950 import Ascend950KernelRequirement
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
