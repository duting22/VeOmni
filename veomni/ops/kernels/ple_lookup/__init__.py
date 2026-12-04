"""Node-local lookup in a frozen FP32 or BF16 table."""

from ...registry import register_op
from .._ascend950 import Ascend950KernelRequirement


def _lookup(ids, *, table, output_dtype):
    from .node_shared_host import prefetch

    return prefetch(table, ids, output_dtype).take()


register_op(
    "ple_lookup",
    "standard",
    "node_shared_host",
    wrapper=_lookup,
    requirement=Ascend950KernelRequirement(),
    requires=("torch_npu",),
    description="Node-local CPU embedding lookup with pinned asynchronous transfers",
)
