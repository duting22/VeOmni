"""Compressed causal block selection on Ascend 950."""

from ...registry import register_op
from .._ascend950 import Ascend950KernelRequirement
from .ascendc import select_block_starts


register_op(
    "qsa_indexer",
    "standard",
    "ascendc",
    wrapper=select_block_starts,
    requirement=Ascend950KernelRequirement(),
    requires=("cann_ops_transformer",),
    description="LightningIndexerV2 compressed causal block selection with FP32 cutoff repair",
)
