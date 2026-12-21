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

"""Optional local small-page backing for Ascend 950DT activation offload."""

import atexit
import ctypes
import math
import mmap
import os
import sys
import weakref
from collections import OrderedDict
from pathlib import Path

import torch

from ..utils import logging
from ..utils.device import get_device_name


logger = logging.get_logger(__name__)

_PAGE = 4096
_LARGE_ORDER = 9  # 2 MiB with 4 KiB base pages.
_ACL_HOST_REG_PINNED = 0x10000000
# Leave headroom for unrelated allocations and concurrent requests from local ranks.
_SOCKET_RESERVE = 4 << 30
_NODE_RESERVE = 24 << 30
_failed_unregistrations = []


def _parse_list(text):
    values = set()
    for item in text.strip().split(","):
        first, _, last = item.partition("-")
        values.update(range(int(first), int(last or first) + 1))
    return values


def _local_nodes():
    """Use the worker's CPU affinity, never a fixed mapping from rank to socket."""
    affinity = os.sched_getaffinity(0)
    root = Path("/sys/devices/system")
    sockets = {}
    status = Path("/proc/self/status").read_text()
    allowed = _parse_list(status.partition("Mems_allowed_list:")[2].split("\n")[0])
    for path in (root / "node").glob("node[0-9]*/cpulist"):
        cpus = _parse_list(path.read_text())
        package = int((root / f"cpu/cpu{min(cpus)}/topology/physical_package_id").read_text())
        if package < 0:
            raise ValueError("unknown CPU package")
        sockets.setdefault(package, {})[int(path.parent.name[4:])] = cpus
    for nodes in sockets.values():
        if affinity <= set().union(*nodes.values()):
            local = {n: cpus for n, cpus in nodes.items() if n in allowed}
            if local:
                ranks = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
                return local, (ranks + len(sockets) - 1) // len(sockets)
    raise ValueError("CPU affinity must identify one socket with accessible NUMA memory")


def _local_memory(nodes):
    """Snapshot free bytes in small and large Normal-zone blocks for each node."""
    result = {}
    with open("/proc/buddyinfo") as f:
        for line in f:
            fields = line.split()
            node = int(fields[1].rstrip(","))
            if fields[3] == "Normal" and node in nodes:
                sizes = [int(count) * (_PAGE << order) for order, count in enumerate(fields[4:])]
                if len(sizes) <= _LARGE_ORDER:
                    raise ValueError("missing large block orders in /proc/buddyinfo")
                result[node] = (sum(sizes[:_LARGE_ORDER]), sum(sizes[_LARGE_ORDER:]))
    if not result:
        raise ValueError("missing local Normal zones in /proc/buddyinfo")
    return result


def _unregister(pid, unregister, address, mapping):
    # Forked workers have neither the DONTFORK mapping nor its ACL registration.
    if os.getpid() != pid:
        return
    rc = unregister(address)
    if rc:
        # Do not let the OS reuse a virtual address still registered with ACL.
        _failed_unregistrations.append(mapping)
        logger.error(f"aclrtHostUnregister failed with code {rc}.")
    return rc


def _register(key, size, cpus):
    """Fault private pages on the chosen node before pinning the mapping for DMA."""
    lib = ctypes.CDLL("libascendcl.so")
    register = lib.aclrtHostRegisterV2
    register.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    register.restype = ctypes.c_int
    unregister = lib.aclrtHostUnregister
    unregister.argtypes = [ctypes.c_void_p]
    unregister.restype = ctypes.c_int

    mapping = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    mapping.madvise(mmap.MADV_NOHUGEPAGE)
    mapping.madvise(mmap.MADV_DONTFORK)
    shape, stride, dtype = key
    buffer = torch.frombuffer(mapping, dtype=dtype, count=math.prod(shape))
    buffer.as_strided_(shape, stride)
    address = buffer.data_ptr()
    original = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, original & cpus or cpus)
        ctypes.memset(address, 0, size)
    finally:
        os.sched_setaffinity(0, original)

    rc = register(address, size, _ACL_HOST_REG_PINNED)
    if rc:
        raise RuntimeError(f"aclrtHostRegisterV2 failed with code {rc}")
    # The finalizer owns the mapping until ACL has released it. Only idle
    # buffers are dropped at interpreter exit, before torch_npu shuts down.
    cleanup = weakref.finalize(buffer, _unregister, os.getpid(), unregister, address, mapping)
    cleanup.atexit = False
    if not buffer.is_pinned():
        cleanup()
        raise RuntimeError("registered buffer is not recognized as pinned")
    return buffer


def _clear_idle(pool_ref):
    pool = pool_ref()
    if pool is not None:
        pool._idle.clear()


class RegisteredActivationPool:
    """Remember native capacity by layout and retain only explicitly registered buffers.

    The parent pool serializes acquire/release. A native credit represents a
    previous concurrent allocation, even when the native idle cache is disabled.
    Only demand beyond that high-water mark needs a new capacity check.
    """

    @classmethod
    def create(cls, limit):
        try:
            if (
                sys.platform != "linux"
                or mmap.PAGESIZE != _PAGE
                or not get_device_name().startswith(("Ascend950", "Ascend910_95"))
            ):
                raise ValueError("requires Linux, 4 KiB pages and an Ascend 950")
            nodes, ranks = _local_nodes()
            return cls(limit, nodes, ranks)
        except (OSError, ValueError, RuntimeError) as error:
            logger.warning(f"Using native activation buffers only: {error}")
            return None

    def __init__(self, limit, nodes, ranks):
        self.limit = limit
        self.nodes = nodes
        self.ranks = ranks
        self.registered_bytes = 0
        self._addresses = set()
        self._idle = {}
        self._native = OrderedDict()
        atexit.register(_clear_idle, weakref.ref(self))

    def acquire(self, tensor, key):
        if self._native.get(key):
            self._native[key] -= 1
            return None
        idle = self._idle.get(key)
        if idle:
            return idle.pop()

        # Charge the full backing allocation, even when the first microbatch is short.
        capacity = math.prod(key[0]) * tensor.element_size()
        size = (capacity + _PAGE - 1) // _PAGE * _PAGE
        if size < _PAGE << _LARGE_ORDER or size + self.registered_bytes > self.limit or not tensor.is_contiguous():
            return None
        try:
            memory = _local_memory(self.nodes)
            demand = self.ranks * size
            if sum(large for _, large in memory.values()) >= _SOCKET_RESERVE + demand:
                return None
            # Prefer already fragmented space. Keep a reserve on the target node.
            candidates = [node for node, (small, large) in memory.items() if small + large >= _NODE_RESERVE + demand]
            if not candidates:
                return None
            node = max(candidates, key=lambda n: memory[n][0])
            buffer = _register(key, size, self.nodes[node])
        except (AttributeError, OSError, ValueError, RuntimeError, MemoryError) as error:
            logger.warning(f"Using native activation buffers for remaining allocations: {error}")
            self.limit = self.registered_bytes
            return None

        if not self.registered_bytes:
            logger.info(f"Registering local activation buffers on NUMA node {node}, pool limit {self.limit} bytes.")
        self._addresses.add(buffer.data_ptr())
        self.registered_bytes += size
        return buffer

    def release(self, buffer, key):
        # SwapTensor has synchronized the last DMA event before returning ownership.
        if buffer.data_ptr() in self._addresses:
            self._idle.setdefault(key, []).append(buffer)
            return True
        self._native[key] = self._native.get(key, 0) + 1
        self._native.move_to_end(key)
        if len(self._native) > 128:  # Bound metadata for variable-length training.
            self._native.popitem(last=False)
        return False
