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

"""Per-microbatch sequence layouts for NPU packed GDN training."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


def prepare_chunk_indices_list(cu_seqlens: list[int] | Tensor, chunk_size: int) -> list[int]:
    """Build the flattened host-side sequence and chunk index table."""
    if isinstance(cu_seqlens, Tensor):
        cu_seqlens = [int(x) for x in cu_seqlens.detach().cpu().tolist()]

    indices: list[int] = []
    for seq_idx in range(len(cu_seqlens) - 1):
        length = int(cu_seqlens[seq_idx + 1]) - int(cu_seqlens[seq_idx])
        if length <= 0:
            continue
        for chunk_idx in range((length + chunk_size - 1) // chunk_size):
            indices.extend([seq_idx, chunk_idx])
    return indices


@dataclass(frozen=True)
class ConvSequenceLayout:
    """Host arguments shared by AscendC convolution and SiLU recomputation."""

    bounds: list[int]
    cache_indices: list[int]
    initial_state_mode: list[int]

    @classmethod
    def from_bounds(cls, bounds: list[int]) -> ConvSequenceLayout:
        num_seqs = len(bounds) - 1
        return cls(bounds, list(range(num_seqs)), [0] * num_seqs)


class PackedGDNMetadata:
    """Read-only layouts for one forward, kept opaque to FSDP's recursive input casts.

    FSDP walks dataclasses and built-in containers, copying even their host
    integer lists at each wrapped layer. The device tensor here is an integer
    index already on the consumer's device and needs no mixed-precision cast.
    """

    def __init__(
        self, cu_seqlens: Tensor, batch: int, length: int, device: torch.device, conv_impl: str, chunk_impl: str
    ):
        if batch != 1 or cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError("Packed GDN requires batch size one and a one-dimensional int32/int64 boundary tensor.")
        bounds = cu_seqlens.tolist()
        lengths = tuple(end - start for start, end in zip(bounds, bounds[1:]))
        if not lengths or bounds[0] != 0 or bounds[-1] != length or min(lengths) <= 0:
            raise ValueError(
                "Qwen4-Exp packed GDN boundaries must cover the full input with positive-length documents."
            )
        self.lengths = lengths
        self.bounds = bounds
        self.conv_layout = ConvSequenceLayout.from_bounds(bounds) if conv_impl == "fla_npu" else None
        self.conv_device_bounds = (
            cu_seqlens.to(device=device, non_blocking=True).contiguous() if conv_impl == "triton" else None
        )
        # The stable AscendC recurrence requires chunk_size=64 in both directions.
        self.chunk_indices_list = {"64": prepare_chunk_indices_list(bounds, 64)} if chunk_impl == "fla_npu" else None
