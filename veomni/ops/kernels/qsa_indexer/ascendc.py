"""Select complete blocks with LightningIndexerV2 and VeOmni's FP32 tie convention."""

import math
from functools import cached_property
from itertools import accumulate

import torch


class PackedBlockLayout:
    """Forward-local CANN metadata for documents with at least one compressed key."""

    def __init__(self, lengths, ratio, device, *, prefix_lengths=None, query_offset=0, key_rows=None):
        self.lengths = lengths
        self.prefix_lengths = lengths if prefix_lengths is None else prefix_lengths
        self.query_offset = query_offset
        self.key_rows = slice(None) if key_rows is None else key_rows
        self.ratio = ratio
        self.device = device
        # A short local fragment can still see complete blocks on an earlier rank.
        self.active_lengths = tuple(q for q, p in zip(lengths, self.prefix_lengths) if p >= ratio)
        self.active_prefixes = tuple(p for p in self.prefix_lengths if p >= ratio)
        self.max_blocks = max(self.active_prefixes, default=0) // ratio
        self._shapes = {}

    @cached_property
    def active_rows(self):
        """Select query rows belonging to documents with complete blocks."""
        if len(self.active_lengths) == len(self.lengths):
            return None
        return torch.cat(
            [
                torch.arange(end - length, end, device=self.device)
                for length, end, prefix in zip(self.lengths, accumulate(self.lengths), self.prefix_lengths)
                if prefix >= self.ratio
            ]
        )

    @cached_property
    def options(self):
        """Build compressed packed boundaries once on the current device."""
        lengths, prefixes, ratio = self.active_lengths, self.active_prefixes, self.ratio
        n = len(lengths)
        boundaries = torch.tensor(
            [0, *accumulate(lengths), 0, *accumulate(p // ratio for p in prefixes), *(p % ratio for p in prefixes)],
            dtype=torch.int32,
            device=self.device,
        )
        cu_q, cu_k, residual = boundaries.split((n + 1, n + 1, n))
        return dict(
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            cmp_residual_k=residual if ratio > 1 else None,
            layout_q="TND",
            layout_k="TND",
            mask_mode=3,
            cmp_ratio=ratio,
        )

    def native_inputs(self, heads, dim, k):
        """Reuse the tiling metadata and constant head weights for a given kernel shape."""
        from cann_ops_transformer.ops import lightning_indexer_metadata

        shape = heads, dim, k
        if shape not in self._shapes:
            metadata = lightning_indexer_metadata(
                heads,
                1,
                dim,
                k,
                batch_size=len(self.active_lengths),
                max_seqlen_q=max(self.active_lengths),
                max_seqlen_k=self.max_blocks,
                **self.options,
            )
            weights = torch.full(
                (sum(self.active_lengths), heads), 1 / math.sqrt(dim), device=self.device, dtype=torch.float32
            )
            self._shapes[shape] = metadata, weights
        return self._shapes[shape]


@torch.no_grad()
def select_block_starts(q, keys, block_starts, block_docs, query_docs, doc_starts, *, layout, topk):
    """Return int32 batch-row-relative token starts, with -1 in unused slots.

    Q is [batch, local sequence, heads, 128]. Keys are pooled and rotated in
    rank-major order. The caller supplies the incomplete causal tail separately.
    """
    batch, seq, heads, dim = q.shape
    ratio = layout.ratio
    if dim != 128 or q.dtype not in (torch.float16, torch.bfloat16) or keys.dtype != q.dtype:
        raise ValueError("CANN QSA requires FP16 or BF16 Q/K with indexer head dimension 128.")
    if ratio not in (1, 4, 128) or not 0 < topk < 2048:
        raise ValueError("CANN QSA requires a compression ratio of 1, 4 or 128 and 1 <= block top-k < 2048.")
    width = min(topk, keys.size(0))
    pos = torch.arange(layout.query_offset, layout.query_offset + seq, device=q.device, dtype=torch.int32)
    pos = pos.expand(batch, -1)
    starts = doc_starts.to(torch.int32)
    visible = (pos - starts + 1) // ratio
    if layout.max_blocks <= topk:
        local = torch.arange(width, device=q.device, dtype=torch.int32)
        return (starts[..., None] + ratio * local).masked_fill(local >= visible[..., None], -1)

    from cann_ops_transformer.ops import lightning_indexer

    native_k = topk + 1
    metadata, weights = layout.native_inputs(heads, dim, native_k)
    flat_q = q.reshape(-1, heads, dim).contiguous()
    active = layout.active_rows
    native_q = flat_q if active is None else flat_q.index_select(0, active)
    # Keep the full gathered keys below for FP32 tie repair.
    indices, values = lightning_indexer(
        native_q,
        keys[layout.key_rows, None].contiguous(),
        weights,
        native_k,
        metadata=metadata,
        return_value=1,
        **layout.options,
    )
    # CANN returns a top-k set, not a score-sorted list. Drop the weakest
    # candidate and take the gap to the runner-up, irrespective of their slots.
    ids = indices[:, 0]
    scores = values[:, 0].masked_fill(ids < 0, -1.0)  # all valid scores are nonnegative
    weakest, slots = scores.topk(2, dim=-1, largest=False)
    local = ids.scatter(1, slots[:, :1], ids[:, -1:])[:, :topk]
    starts = starts.flatten() if active is None else starts.flatten()[active]
    visible = visible.flatten() if active is None else visible.flatten()[active]
    selected = (starts[:, None] + local * ratio).masked_fill(local < 0, -1)

    # ReLU can produce a large tie group. Use the original full pack key order
    # and topk (including masked blocks) for rows near the pruning boundary.
    right, left = weakest.unbind(-1)
    tolerance = 1e-4 * (1 + torch.maximum(left.abs(), right.abs()))
    gap = left - right
    ambiguous = (visible > topk) & ((gap <= tolerance) | ~torch.isfinite(gap))
    rows = ambiguous.nonzero().flatten()
    chunk = max(1, 16 * 1024 * 1024 // (heads * keys.size(0)))
    for start in range(0, rows.numel(), chunk):
        subset = rows[start : start + chunk]
        scores = torch.einsum("blhd,nd->blnh", native_q[subset][None].float(), keys.float())
        scores = scores.relu().sum(-1)[0] / math.sqrt(dim)
        packed = subset if active is None else active[subset]
        valid = (query_docs.flatten()[packed, None] == block_docs) & (
            block_starts + ratio - 1 <= pos.reshape(-1)[packed, None]
        )
        order = scores.masked_fill(~valid, -1.0).topk(topk, dim=-1).indices
        selected[subset] = block_starts[order].to(torch.int32)
    if active is not None:
        selected = selected.new_full((batch * seq, width), -1).index_copy_(0, active, selected)
    return selected.reshape(batch, seq, width)
