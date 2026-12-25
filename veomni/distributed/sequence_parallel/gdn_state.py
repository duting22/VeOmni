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

"""Convolution history and recurrent state exchange for equal GDN sequence shards."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class GDNStateExchange:
    """Local sample boundaries and dependencies on neighboring SP ranks.

    `history` counts tokens of the first local sample before this shard.
    `previous_ranks` and `following_ranks` count ranks that share the first
    and last local samples, respectively. Both samples can be the same.
    `active` is shared by the group, even for a shard with no dependencies.
    """

    group: dist.ProcessGroup
    rank: int
    cu_seqlens: tuple[int, ...]
    previous_ranks: int
    following_ranks: int
    history: int
    active: bool

    @classmethod
    def from_lengths(cls, lengths, local_length, rank, size, group):
        """Clip packed samples to the original SP cut, including partial chunks."""
        edges = tuple(accumulate(lengths or (local_length * size,), initial=0))
        left, right = rank * local_length, (rank + 1) * local_length
        first = bisect_right(edges, left)
        last = bisect_left(edges, right)
        start, end = edges[first - 1], edges[last]
        cu = (0, *(edge - left for edge in edges[first:last]), local_length)
        # Every rank participates if any sample crosses a cut, including ranks
        # whose own first and last samples are entirely local.
        active = any(cut not in edges for cut in range(local_length, edges[-1], local_length))
        return cls(
            group, rank, cu, rank - start // local_length, (end - 1) // local_length - rank, left - start, active
        )

    def gather(self, tensor):
        """Gather one fixed-size payload per rank, in SP group order."""
        size = dist.get_world_size(self.group)
        result = tensor.new_empty(size * tensor.numel())
        dist.all_gather_into_tensor(result, tensor.contiguous().view(-1), group=self.group)
        return result.view(size, *tensor.shape)

    def prepare_conv(self, x, kernel_size):
        """Extend only the first local sample with its causal convolution history."""
        width = kernel_size - 1
        prefix = min(self.history, width)
        if self.active and width:
            if width > x.size(1):
                raise ValueError("GDN state exchange requires at least kernel_size - 1 tokens per shard.")
            x = _ConvHistory.apply(x, self, width, prefix)
        bounds = [0, *(offset + prefix for offset in self.cu_seqlens[1:])]
        return x, torch.tensor(bounds, dtype=torch.int32, device="cpu")


class _ConvHistory(torch.autograd.Function):
    """Return the gradient of each borrowed prefix to its preceding rank."""

    @staticmethod
    def forward(ctx, x, state_exchange, width, prefix):
        ctx.state_exchange, ctx.width, ctx.prefix = state_exchange, width, prefix
        tails = state_exchange.gather(x[:, -width:])
        if not prefix:
            return x
        return torch.cat((tails[state_exchange.rank - 1, :, -prefix:], x), dim=1)

    @staticmethod
    def backward(ctx, grad):
        state_exchange, width, prefix = ctx.state_exchange, ctx.width, ctx.prefix
        send = grad.new_zeros(grad.size(0), width, grad.size(2))
        if prefix:
            send[:, -prefix:].copy_(grad[:, :prefix])
        received = state_exchange.gather(send)
        dx = grad[:, prefix:]
        if state_exchange.following_ranks:
            dx = dx.clone()
            dx[:, -width:].add_(received[state_exchange.rank + 1])
        return dx, None, None, None
