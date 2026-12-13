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

"""QHC gated mixing, final mixing, and residual writeback.

Ascend 950 supports Ascend C for mixing and Triton for residual writeback.
"""

from ...registry import register_op
from .._ascend950 import Ascend950KernelRequirement
from . import ascendc, eager, residual


register_op("qhc", "residual", "eager", wrapper=residual.eager, description="Broadcast four-way residual writeback")
register_op(
    "qhc",
    "residual",
    "triton",
    wrapper=residual.triton,
    description="Ascend 950 fused four-way residual writeback for large contiguous inputs",
    requirement=Ascend950KernelRequirement(),
    requires=("triton", "torch_npu"),
)


register_op(
    "qhc",
    "gated",
    "eager",
    wrapper=eager.gated,
    description="PyTorch grouped offset normalization, native QHC projections, gated mixing and injection",
)

register_op(
    "qhc",
    "mixer",
    "eager",
    wrapper=eager.mixer,
    description="PyTorch grouped offset normalization, native QHC projections and gated mixing",
)

register_op(
    "qhc",
    "gated",
    "ascendc",
    wrapper=ascendc.gated,
    description="Ascend 950 CANN TextGatedResidual forward and backward with injection",
    requirement=Ascend950KernelRequirement(),
    requires=("cann_ops_transformer_qhc_trial", "torch_npu"),
)

register_op(
    "qhc",
    "mixer",
    "ascendc",
    wrapper=ascendc.mixer,
    description="Ascend 950 CANN TextGatedResidual forward and backward without injection",
    requirement=Ascend950KernelRequirement(),
    requires=("cann_ops_transformer_qhc_trial", "torch_npu"),
)
