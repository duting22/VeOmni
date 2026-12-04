"""Node-shared storage of frozen Qwen4-Exp n-gram weights on Ascend 950."""

import json
import mmap
import os
import tempfile
import weakref
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

from veomni.ops.kernels._ascend950 import require_ascend950
from veomni.ops.kernels.ple_lookup.node_shared_host import HostTableReader, prefetch


class HostTable:
    def __init__(self, module, prefix, device, dtype=torch.float32):
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"Unsupported host PLE table dtype: {dtype}")
        self.dtype = dtype
        self.logical_rows = module.rows_per_checkpoint_shard
        self.stride = module.padded_rows_per_shard
        self.parts = module.split_ngram_parts
        self.width = module.host_width
        self.prefix = prefix
        self.device = device
        self.reader = None
        self.ready = False
        self.views = {}

    @property
    def nbytes(self):
        return self.parts * self.stride * self.width * self.dtype.itemsize

    def map_views(self, mapping):
        count = self.stride * self.width
        weight = torch.frombuffer(mapping, dtype=self.dtype, count=self.parts * count).view(-1, self.width)
        self.reader = HostTableReader(weight, self.logical_rows, self.stride, self.device)
        for i in range(self.parts):
            # A checkpoint shard has its own storage extent. Serializing a
            # single view must never pull in the entire node's table.
            self.views[f"{self.prefix}.shard_{i}.weight"] = torch.frombuffer(
                mapping, dtype=self.dtype, count=count, offset=i * count * self.dtype.itemsize
            ).view(self.stride, self.width)

    def close(self):
        self.ready = False
        self.reader.close()
        self.views.clear()

    def load_hf(self, root):
        index = root / "model.safetensors.index.json"
        files = json.loads(index.read_text())["weight_map"] if index.is_file() else None
        scale = self.prefix + ".weight_scale"
        if files and scale in files:
            raise ValueError(f"Expected dense PLE checkpoint, found {scale}")
        chunk = max(1, (16 << 20) // (4 * self.width))
        for name, target in self.views.items():
            with safe_open(
                str(root / (files[name] if files is not None else "model.safetensors")), framework="pt"
            ) as f:
                if files is None and scale in f.keys():
                    raise ValueError(f"Expected dense PLE checkpoint, found {scale}")
                source = f.get_slice(name)
                rows, cols = source.get_shape()
                if (
                    rows not in (self.logical_rows, self.stride)
                    or cols != self.width
                    or source.get_dtype()
                    not in (
                        "F32",
                        "BF16",
                        "F16",
                    )
                ):
                    raise ValueError(f"Invalid {name}: {source.get_shape()} {source.get_dtype()}")
                for start in range(0, rows, chunk):
                    end = min(start + chunk, rows)
                    target[start:end].copy_(source[start:end])
                # The fresh tmpfs allocation already contains zeros in the padding.


def prefetch_host_tables(text_model, input_ids, dtype, cu_seq_lens_q, packed_positions=None):
    requests = {}
    for layer_id in text_model.config.ple_layer_ids:
        index = layer_id - 1
        if index >= text_model.config.num_hidden_layers:
            continue
        embedding = text_model.layers[index].ple.ple_embedding
        table = embedding.host_table
        if table is None:
            raise RuntimeError("The node-shared PLE table has not been loaded.")
        ids = embedding.ngram_ids(input_ids, None, cu_seq_lens_q, packed_positions)
        requests[index] = prefetch(table, ids, dtype)
    return requests


class NodeSharedPLE:
    def __init__(self, model, checkpoint, group, dtype=torch.float32):
        require_ascend950()
        self.group = group
        self.tables = []
        local_rank = dist.get_rank(group)
        device = torch.device("npu", torch.npu.current_device())
        with ExitStack() as resources:
            for name, module in model.named_modules():
                if getattr(module, "host_lookup", None) is None:
                    continue
                table = HostTable(module, f"{name}.ngram_embedding", device, dtype)
                length = (table.nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
                with ExitStack() as files:
                    info = [None, None]
                    if local_rank == 0:
                        try:
                            file = files.enter_context(
                                tempfile.NamedTemporaryFile(prefix="veomni-ple-", dir="/dev/shm")
                            )
                            space = os.fstatvfs(file.fileno())
                            available = space.f_bavail * space.f_frsize
                            if length > available:
                                raise OSError(f"PLE needs {length} bytes in /dev/shm, {available} available")
                            os.posix_fallocate(file.fileno(), 0, length)
                            info[0] = file.name
                        except Exception as exc:
                            info[1] = repr(exc)
                    dist.broadcast_object_list(info, src=dist.get_global_rank(group, 0), group=group)
                    if info[1]:
                        raise RuntimeError(info[1])
                    error = None
                    try:
                        with open(info[0], "r+b") as handle:
                            region = mmap.mmap(handle.fileno(), length, access=mmap.ACCESS_WRITE)
                        table.map_views(region)
                        resources.callback(table.close)
                        if local_rank == 0 and checkpoint:
                            table.load_hf(Path(checkpoint))
                    except Exception as exc:
                        error = repr(exc)
                    errors = [None] * dist.get_world_size(group)
                    dist.all_gather_object(errors, error, group=group)
                    if any(errors):
                        raise RuntimeError(f"Loading {table.prefix} failed: {errors}")
                table.ready = checkpoint is not None
                module.host_table = table
                self.tables.append(table)
            if not self.tables:
                raise ValueError("node_shared_host requires at least one Qwen4-Exp PLE layer")
            self.close = weakref.finalize(model, resources.pop_all().close)

    def checkpoint_views(self, loading=False):
        group = self.group if loading else dist.group.WORLD
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        return {
            name: view
            for table in self.tables
            for i, (name, view) in enumerate(table.views.items())
            if i % size == rank
        }

    def restored(self):
        dist.barrier(group=self.group)
        for table in self.tables:
            table.ready = True

    def begin_restore(self):
        for table in self.tables:
            table.ready = False
            table.reader.worker.submit(lambda: None).result()
        torch.npu.synchronize(self.tables[0].device)
        dist.barrier(group=self.group)


def initialize_host_ple(model, checkpoint, dtype=torch.float32):
    size = int(os.environ["LOCAL_WORLD_SIZE"])
    group, _ = dist.new_subgroups(group_size=size, backend="gloo", timeout=timedelta(minutes=30))
    if dist.get_world_size() == size:
        model._node_shared_ple = NodeSharedPLE(model, checkpoint, group, dtype)
        return
    host, error = None, None
    try:
        host = NodeSharedPLE(model, checkpoint, group, dtype)
    except Exception as exc:
        error = repr(exc)
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        if host is not None:
            host.close()
        raise RuntimeError(f"Initializing node-local PLE weights failed: {errors}")
    model._node_shared_ple = host
