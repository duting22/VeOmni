# Qwen4-Exp integration status

Supported in this correctness stage:

- GPU and NPU VLM supervised fine-tuning with Ulysses sequence parallelism, plus
  GPU context parallelism (`cp_size > 1`).
- GatedDeltaNet sequence-to-head all-to-all by default, with optional
  state exchange on Ascend.
- By default VisionModel follows Qwen3.5's SP path. Each rank runs patch embedding and
  merger on its local visual-token shard, vision attention scopes `use_parallel_state`
  to a temporary Ulysses SP state so standard attention performs sequence/head
  exchange over the active SP/CP group, and only the merged features are
  gathered for the global placeholder scatter.
- CP-style QSA selection plus main-attention KV all-gather. The indexer uses
  local block pooling, compressed-row all-gather, and local queries to return
  local `[B, S_local, K]` compact global token indices; `Qwen4ExpTextAttention`
  keeps `query_states` local (`[B, H_q, S_local, D]`) with all query heads intact
  and all-gathers only `key_states` and `value_states` (`[B, H_kv, S_global, D]`).
  `qsa_attention_implementation=eager` expands compact indices to a local-query
  `[B, 1, S_local, S_global]` mask, while `qsa_attention_implementation=tilelang`
  runs the gather-based TileLang sparse-attention kernel
  (`veomni/ops/kernels/qsa_attention/`, bf16, NVIDIA CUDA) directly on the local
  query shard and all-gathered KV with full GQA head grouping preserved.
  Explicit cu-seqlens isolate packed samples consistently for SP/CP=1 and SP/CP>1.
- PLE n-gram token halos and differentiable dilated-convolution halos across
  Ulysses or context-parallel shard boundaries, while persistent PLE table
  routing remains on the independent `ple_fsdp × ple` mesh. Packed metadata is
  computed once per model forward; n-gram histories reset at local sample
  offsets, and convolution correction is bounded to the first
  `(kernel_size - 1) * dilation` outputs of each sample in fixed-size chunks.
  Interior tokens retain the original convolution and SP halo, with no added
  collective or checkpoint parameter.
- VeOmni fused cross-entropy and fused MoE dispatch, with sequence-local router
  logits and padding masks for auxiliary load-balancing loss.
- Concurrent PLE and MoE expert parallelism: PLE tables use the persistent
  two-dimensional `ple_fsdp × ple` layout while expert tensors use the
  independent `ep_fsdp × ep` layout.
- Scalable loading and training of the released ~95 GiB PLE table:
  - preserve its 128 checkpoint-native embedding shards instead of
    concatenating them;
  - persistently shard every table by rows over `ple` and columns over the
    complementary `ple_fsdp` dimension;
  - stream only the local row-by-column rectangle and zero-pad final rows;
  - keep PLE weights outside FSDP2, eliminating their forward/backward
    parameter all-gathers;
  - route lookup requests and differentiable column slices over the flattened
    PLE mesh, so every rank may process a different sample.
- Explicitly discarding `mtp.*` checkpoint tensors; MTP loss is not supported.

The internal example uses `ple_size=8`, `ep_size=4`,
`broadcast_model_weights_from_rank0=false`, and
`ep_sharded_stream_load=true`. The world size and every padded PLE shard row
count must be divisible by `ple_size`; the number of experts must be divisible
by `ep_size`. PLE and EP may be enabled together because their parameter sets
and communication meshes are independent.

The implementation details and constraints of this Qwen4-Exp-only local
parallel path are documented in
[Qwen4-Exp PLE Two-Dimensional Parallelism](../../../../docs/design/qwen4_exp_ple_2d_parallelism.md).

### BF16 storage for frozen PLE tables

For Qwen4-Exp full SFT on NPU, set `--train.freeze_ple_table=true` and
`--train.frozen_ple_table_bf16=true` to store the frozen n-gram weights in
BF16. The default for the BF16 option is false. With `distributed` lookup
this halves the FP32 table storage on each NPU. With `node_shared_host` it
halves the shared table storage per node. Both paths round checkpoint values
to the storage dtype on load. PLE projections, normalization and convolution
keep their configured precision.

### Shared memory for frozen PLE on Ascend 950

With `train.freeze_ple_table=true` and
`model.ops_implementation.ple_lookup_implementation=node_shared_host`, VeOmni
creates the tables in `/dev/shm`. All ranks on a node must share
that mount. One full-size PLE layer uses **190.74 GiB in FP32 or 95.37 GiB in BF16 per node**, shared by
all eight ranks. Size the mount for all PLE layers plus other shared-memory
users. For example, for one full-size layer, pass `--shm-size=256g` to
`docker run`. Allow sufficient host memory in the container memory limit and
check the available space with `df -h /dev/shm` inside each training
container before launch.

Each rank gathers its selected rows on a CPU worker and transfers the result
in the activation dtype. If a pinned allocation runs out of memory, that rank
uses pageable memory and a blocking copy for the affected IDs or rows. It
retries pinned allocation on the next lookup. Packed VLM training starts the
lookup before vision encoding when the token IDs and boundaries are available.
With Ulysses, each rank masks its local IDs and exchanges n-gram history at
shard boundaries before submitting only its own rows to the CPU worker.
The result belongs to the microbatch and is reused by its checkpointed
layer during backward. Allow additional host memory for the per-rank gather
workspace and the rows of live microbatches.

### Round-robin MoE routing for benchmarks

Enable deterministic round-robin expert selection with
`--model.force_moe_load_balance true`. This option defaults to false and
currently supports only the `qwen4_exp` model in the VLM trainer.

When every rank in an EP group routes the same number of tokens per microbatch,
expert token counts across the group differ by at most one. If ranks route
different numbers of tokens, group-wide expert counts can differ by more than one.

Each rank constructs and caches its own expert IDs without communicating token
counts. Each layer scores those IDs with its own gate and uses the configured
TopK probability normalization. Both `fused_npu` and `megamoe_npu` accept the
same assignments. Enable the option on both sides of a backend accuracy comparison.
The optional router auxiliary loss still measures the original gate logits.

### MegaMoE shared expert overlap

With `moe_implementation: megamoe_npu`, set `--model.megamoe_shared_expert_overlap true`
to run the shared MLP and gate on a separate NPU stream. VeOmni starts the EP
route summary copy to pinned host memory before submitting the shared branch.
Routing waits for the copy, and the two streams join before their outputs are
added. This also applies during checkpoint replay. The option defaults to false.
Routes without a summary readback run the shared branch inline.

### Prefetch decoder inputs during attention backward

To overlap the transfer of a decoder input with the next block's attention
backward pass, enable asynchronous offload and select `attention_grad`.

```bash
--model.accelerator.offload_config.enable_async_activation=true \
--model.accelerator.offload_config.activation_offload_prefetch=attention_grad
```

By default, `attention_grad` selects all text decoder blocks and keeps the last
block's input on the device. To select a subset, use `activation_offload_modules`
to match at least two text blocks. Each selected block must use non-reentrant
full-block checkpointing.

When the output gradient reaches a GDN, QSA, or full attention module, a
separate stream restores the preceding selected block's input from CPU memory.
If the gradient hook does not run, the block loads its input on demand.

For ViT attention SAC, use `--model.basic_modules Qwen4ExpVisionBlock` to apply
the selective recomputation policy to the vision tower. Text blocks retain
full-block checkpointing.

### FSDP vision forwards

By default, FSDP ranks run the vision tower twice per microbatch, once for
images and once for videos. A rank runs a dummy forward for each missing
modality to keep vision collectives aligned.

Set `--model.merge_vision_inputs=true` in the VLM trainer to run the shared
vision tower once per microbatch. The collator packs image patches followed
by video patches before sequence-parallel padding and slicing. Each image
and each temporal slice of a video keeps its own attention boundary. After
spatial merging and any sequence-parallel gather, the model uses the original
image and video masks to restore the embeddings to their prompt positions.
Only text-only FSDP ranks need a dummy forward.

This can reduce FSDP waits when ranks have similar total patch counts but
different proportions of images and videos. Each rank keeps its own samples.

### Vision data parallelism within a text SP group

Set `--model.vision_dp_when_sp=true` to run complete images and video time
slices on individual ranks in the text sequence-parallel group. The default
is `false`. With a single SP rank the option has no effect. Use the same
FlashAttention backend as for the standard vision SP path.

The collator chooses contiguous ranges of complete attention segments near
equal patch counts. Each rank uses local positions and frame boundaries for
all ViT blocks, including recomputation. This skips the per-block Ulysses
exchanges. The model gathers the spatially merged features in input order
before inserting them into the text sequence. FSDP communication and text
sequence parallelism are unchanged.

With `--model.merge_vision_inputs=true` the collator partitions images and
video time slices together. Otherwise it partitions each modality separately.
If a vision call has fewer segments than SP ranks, it uses the standard
Ulysses path. Unequal image resolutions can produce unequal local patch counts.

Known limitations:

- Cache prefill/decode, HSDP replicas of persistent PLE, NPU context
  parallelism, and hybrid CP × Ulysses remain unsupported.
- The default `eager` QSA backend expands compact indices to a dense mask and
  materializes the `[B, H_q, S_local, S_global]` attention-score tensor. Use
  `qsa_attention_implementation=tilelang` (NVIDIA CUDA, bf16) for the 16K
  performance gate; the TileLang backend covers training forward/backward only
  and raises on KV-cache or additive-mask layouts. Nonzero attention dropout
  falls back to eager QSA and therefore loses the sparse kernel's memory
  advantage.
- Ulysses/CP GatedDeltaNet requires non-eager, varlen-capable causal-conv and
  chunk gated-delta-rule kernels. GatedDeltaNet head counts must be divisible by
  the active `ulysses_size`/`cp_size`; QSA attention has no head-divisibility
  constraint because it keeps all query heads local and all-gathers only KV.
  When `chunk_gated_delta_rule_implementation=flash_qla`, GatedDeltaNet
  preserves grouped Q/K heads (`num_k_heads < num_v_heads`) directly into the
  FlashQLA chunk kernel instead of expanding Q/K with `repeat_interleave`.
- PLE n-gram history and its dilated convolution reset at explicit
  `cu_seq_lens_q` packed-sample boundaries. The halo-only fallback remains for
  direct component calls that do not provide packing metadata.
- Distributed PLE training expects pretrained or DCP weights. Initializing from
  scratch after PLE parameters become DTensors is not supported by the upstream
  Hugging Face initializer.

## Optional operator packages for Ascend 950

Use the packages that correspond to the selected backends, together with
their matching CANN operators.

| Package | Version | Used by |
| --- | --- | --- |
| `hyper-multicore` | `0.1.0.dev0` | MegaMoE expert parallelism (`moe_implementation=megamoe_npu`) |
| `cann_ops_transformer` | `1.0.0` | QSA LightningIndexerV2 and fused vision RoPE backward |
| `cann_ops_transformer_qhc_trial` | `1.0.0` | QHC TextGatedResidual (`qhc_implementation=ascendc`), with its custom OPP |

The optional MegaMoE setting `activation_lanes` requires HyperMulticore
build `1065f23ed66929b45baa8c2de3168cd825862b35`. VeOmni checks
`build_commit` in the wheel's `build_info.json` when this setting is enabled.

## Compact QSA indexing on Ascend

Set `--model.ops_implementation.qsa_indexer_implementation=ascendc` to use
the CANN LightningIndexerV2 Ascend C kernel for compressed block selection
with `cp_size=1`. The default is `eager`.

Ulysses ranks share the same compressed-key all-gather as eager selection.
The Ascend C indexer expects one packed row under Ulysses. The standard
collator packs samples along the sequence dimension, so a micro-batch size
greater than one still produces a single row.
For each packed document, the kernel right-aligns this rank's queries with
the key prefix ending at the last local query. The prefix includes complete
blocks from earlier ranks. The indexer keeps the original gathered order
for FP32 tie handling. Each local shard must contain at least one compression
block's worth of tokens. Ranks with no more than the block budget visible
in any document can emit all visible blocks without calling LightningIndexerV2.

On Ascend 950, the `cann_ops_transformer.ops` package must provide both
`lightning_indexer` and `lightning_indexer_metadata`. A compatible configuration
is Ascend 950DT with CANN 9.2.2. The kernel requires
BF16 or FP16 Q/K, a 128-dimensional indexer head,
one KV head, compression ratio 1, 4 or 128, and a block budget below 2,048.
It resolves near-ties using the eager path's FP32 scores and pack-wide
candidate order. Documents shorter than a compression block use only their
causal tail. With `qsa_full_attention=true` the model skips selection.

The indexer uses INT8 for NPU visibility gathers (the resulting mask is still
boolean) and bounded INT32 position arithmetic. Top-k scores and floating
attention arithmetic are unchanged. Positions including compression padding
must fit INT32, matching the output-index contract.

A two-entry host-only LRU caches immutable block metadata keyed by the complete
packed boundaries, compression ratio, local shard length and SP rank/group size.
Blocks are bucketed by owner in one pass, and counts stay on the host. One model
forward prepares the device metadata before the decoder loop and reuses it across
QSA layers and checkpoint recomputation. Only rank-local query segment maps are
materialized. Device tensors are not cached across forwards; direct indexer
calls prepare their own metadata through the same validated path.

## GatedDeltaNet sequence parallelism on Ascend

By default, GDN uses Ulysses to process the full sequence on a subset of
heads. To keep all heads on each rank's original token shard, set

```bash
--model.accelerator.ulysses_size=2 \
--model.gdn_sp_implementation=state_exchange \
--model.ops_implementation.chunk_gated_delta_rule_implementation=fla_npu \
--model.ops_implementation.causal_conv1d_implementation=fla_npu
```

This mode uses the existing SP group with `cp_size=1`. It accepts a single
packed BF16 stream per rank and also supports `triton` causal convolution.
It requires a build of `fla_npu` with the AscendC state preprocessing and
merge kernels and `chunk_bwd_dv_local` (available in the A5 26.10.0 build).
The choice is independent of sparse QSA, full attention and vision partitioning.

Ulysses gives each local head the full sequence before convolution.
With `state_exchange`, each rank keeps its original token shard. For a sample
that spans ranks, the rank handling its continuation takes up to
`kernel_size - 1` preceding QKV projections from the previous rank for
causal convolution. The recurrence exchanges fixed-size state summaries
and combines only those belonging to the same sample.

The two paths are mathematically equivalent in exact arithmetic, including
the backward pass. When an SP boundary splits a sample's 64-token chunk,
the order of BF16 operations changes. Rounding differences can be amplified
in the gradients of `A_log`, `dt_bias` and `in_proj_a.weight`.

## Optional full causal attention in QSA layers

Set `--model.qsa_full_attention true` in the VLM trainer to replace QSA with
full causal attention. This Qwen4-Exp-only option defaults to false and requires
the existing `model.ops_implementation.attn_implementation=flash_attention_2`
selection, `cp_size=1`, and no KV cache. EP and FSDP are supported.

With `--model.accelerator.ulysses_size` greater than one, use
`--model.full_attention_sp_implementation` to choose how text FA2 uses that group.

- `ulysses` (default) exchanges local Q/K/V for full sequences on a subset of
  heads and returns the local token shard. The group size must divide the query
  head count. The FA2 adapter splits or repeats KV heads as needed. For the
  24-query-head, 2-KV-head model with 16 GDN key heads, use 2, 4 or 8 ranks.
- `ulysses_allgather` targets two-rank SP groups on devices such as Ascend
  950DT where AllGather can deliver higher bandwidth than AllToAll. Each
  rank submits only the half destined for its peer and combines the received
  half with its local half. This preserves the Ulysses head partition and
  exchanges the same amount of data between ranks. Backward reverses the
  exchange without summing gradients. Larger groups use standard Ulysses.
- `kv_allgather` keeps queries local and uses the same separate K and V
  AllGather calls as sparse QSA. If a sample starts on an earlier rank, its
  local queries can attend to that sample's prefix. FA2 must support
  bottom-right causal masking (on NPU, the default `NPU_FA2_SPARSE_MODE=3`).
  Long samples spanning several ranks can give later ranks more attention work.

For example, to gather KV across two ranks with the FA2 backend, set

```bash
--model.qsa_full_attention=true \
--model.accelerator.ulysses_size=2 \
--model.full_attention_sp_implementation=kv_allgather
```

The QSA layers skip their indexer, compact selections and QSA metadata preparation.
Their Q/K/V projections, normalization, RoPE, output gate and output projection
are preserved. Packed samples remain isolated by the existing `cu_seqlens`, so
full attention means the causal prefix within each sample, not across the pack.
GDN layers and the vision tower retain their existing paths. Indexer parameters
remain in the state dict for checkpoint compatibility, but are not executed.

This changes model behavior; loss need not match sparse QSA. Accuracy validation
uses full causal attention as the reference. Reported MFU and TFLOP/s use
the same QSA FLOPs estimate in both modes, including the indexer and the
sparse attention pairs within each packed sample.

## Optional Ascend 950 grouped RMSNorm and QHC

On Ascend 950/A5, select the grouped RMSNorm and QHC backends independently.

```yaml
model:
  ops_implementation:
    rms_norm_grouped_implementation: triton
    qhc_implementation: ascendc
```

`rms_norm_grouped_implementation` controls grouped offset norms in PLE and
eager QHC. The default `null` inherits `rms_norm_implementation`. Use `eager`
for PyTorch or `triton` for BF16 inputs with Triton-Ascend.

`qhc_implementation` controls the gated QHC blocks and the final mixer.
The default `eager` calls the norm and projection modules. With `ascendc`,
CANN TextGatedResidual performs grouped normalization inside QHC and requires
BF16 inputs, the `cann_ops_transformer_qhc_trial` wheel and its custom OPP.
Keep FSDP wrapping at the decoder layer. See
[op selection](../../../../docs/design/op_selection.md#qwen4-exp-grouped-rmsnorm-and-qhc)
for projection and hook requirements.

Use `--model.ops_implementation.qhc_residual_implementation triton` on Ascend
950 to fuse the four-way residual writeback after attention and after the MLP.
The default is `eager`. Triton uses contiguous BF16 or FP16 inputs and falls
back to eager when the local residual has fewer than 33,554,432 elements.
This selection is independent of the QHC mixer backend.

## Two-device pipeline regression

Run the daily toy regression with:

```bash
pytest -s tests/e2e/test_e2e_parallel.py::test_qwen4_exp_training_smoke
```

On a host with at least two CUDA or NPU devices, the test uses VLM dummy data,
`ple_size=2`, `ep_size=2`, and `ulysses_size=2` to cover FSDP2 streaming load
and a fused-MoE forward/backward training smoke with finite loss and gradient
norm. It does not load the released 95 GiB PLE table.
