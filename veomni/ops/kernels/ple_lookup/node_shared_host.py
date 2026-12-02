"""Sorted one-ID-per-program PLE gather for Ascend 950 mapped host memory."""

import torch
import triton
import triton.language as tl

from .._ascend950 import ascend950_device


@triton.jit
def _read_row(
    address,
    ids,
    positions,
    out,
    WIDTH: tl.constexpr,
    COLS: tl.constexpr,
    LOGICAL: tl.constexpr,
    STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    WEIGHT_DTYPE: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    key = tl.load(ids + i).to(tl.int64)
    dest = tl.load(positions + i).to(tl.int64)
    valid = (key >= 0) & (key < ROWS)
    row = tl.where(valid, key, 0)
    if STRIDE != LOGICAL:
        row += (row // LOGICAL) * (STRIDE - LOGICAL)
    weight = address.to(tl.pointer_type(WEIGHT_DTYPE))
    for block in range(tl.cdiv(WIDTH, COLS)):
        c = block * COLS + tl.arange(0, COLS)
        values = tl.load(weight + row * WIDTH + c, mask=c < WIDTH, other=0.0)
        tl.store(out + dest * WIDTH + c, tl.where(valid, values, 0.0), mask=c < WIDTH)


def sorted_gather(table, ids, output_dtype):
    if not table.ready or ids.device != table.device or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("PLE lookup requires a loaded table and integer IDs on its registered device")
    dtype = torch.float32 if output_dtype is None else output_dtype
    if dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError(f"Unsupported PLE activation dtype: {dtype}")
    with ascend950_device(ids.device):
        out = torch.empty((*ids.shape, table.width), device=ids.device, dtype=dtype)
        if ids.numel():
            ordered, positions = ids.reshape(-1).sort()
            _read_row[(ids.numel(),)](
                table.address,
                ordered,
                positions,
                out,
                WIDTH=table.width,
                COLS=min(256, triton.next_power_of_2(table.width)),
                LOGICAL=table.logical_rows,
                STRIDE=table.stride,
                ROWS=table.parts * table.logical_rows,
                WEIGHT_DTYPE=tl.bfloat16 if getattr(table, "dtype", torch.float32) == torch.bfloat16 else tl.float32,
            )
        return out
