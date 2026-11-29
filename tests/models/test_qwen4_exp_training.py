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

"""Qwen4-Exp routing, attention dispatch and frozen table contracts."""

import pytest
import torch
from transformers import AutoConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.training_utils import make_eager_ops_config
from veomni.models.configuration_base import as_veomni_config
from veomni.models.transformers.qwen4_exp.generated import patched_modeling_qwen4_exp_npu as modeling
from veomni.models.transformers.qwen4_exp.qhc_fusion import validate_qhc_modules


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_qhc_fusion_rejects_projections_with_hooks_or_bias():
    config = AutoConfig.from_pretrained("tests/toy_config/qwen4_exp_toy").text_config
    as_veomni_config(config, validate=False)._set_ops_implementation(make_eager_ops_config())
    qhc = modeling.Qwen4ExpTextGatedResidual(config)
    validate_qhc_modules(qhc, "ascendc")
    with qhc.hc_norm.register_forward_hook(lambda *_: None), pytest.raises(ValueError, match="hooks"):
        validate_qhc_modules(qhc, "ascendc")
    proj = qhc.block_inject_weight
    qhc.block_inject_weight = torch.nn.Linear(proj.in_features, proj.out_features, bias=True)
    with pytest.raises(ValueError, match="bias-free"):
        validate_qhc_modules(qhc, "ascendc")
