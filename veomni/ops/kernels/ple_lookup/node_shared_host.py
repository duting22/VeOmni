"""Stage frozen CPU embedding rows for Ascend 950."""

import os
from concurrent.futures import ThreadPoolExecutor

import torch

from ....utils import logging


logger = logging.get_logger(__name__)


class HostLookup:
    """A microbatch owns its rows for as long as its checkpoint can replay."""

    def __init__(self, reader, ids, dtype):
        self.reader = reader
        self.dtype = dtype
        flat_ids = ids.reshape(-1)
        host_ids, ids_pinned = reader.allocate_buffer("ids", flat_ids.shape, flat_ids.dtype)
        self.rows, self.rows_pinned = reader.allocate_buffer("rows", (*ids.shape, reader.weight.size(1)), dtype)
        stream = reader.stream
        stream.wait_stream(torch.npu.current_stream(reader.device))
        with torch.npu.stream(stream):
            host_ids.copy_(flat_ids, non_blocking=ids_pinned)
            flat_ids.record_stream(stream)
            ids_ready = stream.record_event()
        self.pending = reader.worker.submit(self._gather_and_transfer, host_ids, ids_ready)
        self.replay = None

    def _gather_and_transfer(self, ids, ids_ready):
        with torch.npu.device(self.reader.device):
            ids_ready.synchronize()
            self.reader.gather(ids, self.rows)
            return self._transfer()

    def _transfer(self):
        stream = self.reader.stream
        with torch.npu.stream(stream):
            output = self.rows.to(self.reader.device, non_blocking=self.rows_pinned)
            return output, stream.record_event()

    def prefetch_backward(self, grad):
        if self.pending is None and self.replay is None:
            self.replay = self._transfer()
        return grad

    def take(self):
        if self.pending is not None:
            output, ready = self.pending.result()
            self.pending = None
        elif self.replay is not None:
            output, ready = self.replay
            self.replay = None
        else:
            output, ready = self._transfer()
        current = torch.npu.current_stream(self.reader.device)
        current.wait_event(ready)
        output.record_stream(current)
        return output


class HostTableReader:
    def __init__(self, weight, logical_rows, stride, device):
        self.weight = weight
        self.logical_rows = logical_rows
        self.stride = stride
        self.device = device
        self.stream = torch.npu.Stream(device=device)
        # Keep event cleanup on the reader's device after the lookup's device context exits.
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ple-lookup", initializer=torch.npu.set_device, initargs=(device,)
        )
        self.scratch = None
        self._warned_pageable = set()

    def allocate_buffer(self, name, shape, dtype):
        """Return a host buffer and whether its transfer can be asynchronous."""
        try:
            return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True), True
        except torch.OutOfMemoryError:
            buffer = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=False)
            if name not in self._warned_pageable:
                logger.warning(
                    "Rank %s failed to pin the PLE %s buffer (%d bytes). Using pageable memory for this transfer.",
                    os.environ.get("RANK", "0"),
                    name,
                    buffer.nbytes,
                )
                self._warned_pageable.add(name)
            return buffer, False

    def gather(self, ids, output):
        # Only the worker accesses scratch. Each request owns its output buffer.
        valid = (ids >= 0) & (ids < self.weight.size(0) // self.stride * self.logical_rows)
        indices = torch.where(valid, ids.long(), 0)
        if self.logical_rows != self.stride:
            indices += (indices // self.logical_rows) * (self.stride - self.logical_rows)
        dest = output.view(indices.numel(), self.weight.size(1))
        rows = dest
        if dest.dtype != self.weight.dtype:
            if self.scratch is None or self.scratch.size(0) < indices.numel():
                self.scratch = self.weight.new_empty(dest.shape)
            rows = self.scratch[: indices.numel()]
        torch.index_select(self.weight, 0, indices, out=rows)
        if not valid.all().item():
            rows[~valid] = 0
        if rows is not dest:
            dest.copy_(rows)

    def close(self):
        self.worker.shutdown(wait=True)
        self.stream.synchronize()
        self.scratch = self.weight = None


def prefetch(table, ids, output_dtype):
    if not table.ready or ids.device != table.device or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("PLE lookup requires a loaded table and integer IDs on its assigned device")
    dtype = output_dtype or torch.float32
    if dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError(f"Unsupported PLE activation dtype: {dtype}")
    return HostLookup(table.reader, ids, dtype)
