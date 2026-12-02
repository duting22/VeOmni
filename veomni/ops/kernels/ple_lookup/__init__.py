"""Node-local lookup in an immutable, mapped FP32 or BF16 table."""

from ...registry import register_op
from .._ascend950 import Ascend950KernelRequirement


def _lookup(ids, *, table, output_dtype):
    from .node_shared_host import sorted_gather

    return sorted_gather(table, ids, output_dtype)


register_op(
    "ple_lookup",
    "standard",
    "node_shared_host",
    wrapper=_lookup,
    requirement=Ascend950KernelRequirement(),
    requires=("triton", "torch_npu"),
    description="Sorted direct reads of a node-local FP32 or BF16 host table",
)
