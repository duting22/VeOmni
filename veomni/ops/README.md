# `veomni.ops`

`veomni.ops` owns VeOmni's tensor-level operation registry and concrete kernel
implementations. Model-specific input normalization, Hugging Face-compatible
signatures, and loss policy belong in `veomni.models`.

Importing `veomni.ops` registers every built-in op family and applies
the process-wide attention integration from `install.py`.

## Layout

```text
veomni/ops/
├── __init__.py          Register built-in families and apply global integrations
├── registry.py          OpEntry, register_op, resolve_op, VeomniOp
├── platform/            GPU platform constraints plus GPU, NPU, and MLU requirements
├── compound.py          Saved-state helpers for ops that call other raw ops
├── config.py            Installed op-selection config read during model construction
├── install.py           Idempotent process-wide attention integration
├── batch_invariant/     Opt-in ATen patch; not a registered op family
└── kernels/             Tensor-level implementations and registrations
```

Python modules maintained by VeOmni document every module, class, and
callable. Directories named `vendor/` mirror external implementations and
retain their upstream source layout and documentation style.

Registered rows use the identity:

```text
(op, variant, implementation, device)
```

Callers select the public `(op, variant, implementation)` triple. The
registry derives `device` from the row's requirement and resolves the current
device first, followed by a device-agnostic row. A row's `requires` metadata
is then checked for discoverable optional module paths without importing vendor
code. This is a static discovery check; actual vendor initialization happens
when the selected implementation runs.

## Built-in families

| Op | Variants | Implementations |
|---|---|---|
| `attention` | `standard` | `eager`, `sdpa`, and FlashAttention/AITER/FlexAttention/MagiAttention/SageAttention names |
| `async_ulysses_qkv`, `async_ulysses_o` | `standard`, `dit` | `eager` orchestration |
| `rms_norm` | `standard`, `deepseek_v4`, `unweighted`, `offset` | `eager`, `liger_kernel`, `torch_npu`, and `triton` where supported; all accept optional `group_size` (Liger and `torch_npu` weighted rows delegate grouped calls to eager) |
| `qhc` | `mixer`, `gated` | Both variants use `qhc_implementation`. The default `eager` calls the original child modules. `triton` and `ascendc` support BF16 on Ascend 950/A5. |
| `qhc` | `residual` | `qhc_residual_implementation` selects `eager` (default) or `triton` for four-way writeback on Ascend 950. Local residuals below 33,554,432 elements use eager. |
| `layer_norm` | `standard` | `eager`, `apex` (`fused_layer_norm_cuda`); nested by async Ulysses QKV when `norm_type="layernorm"` |
| `rope` | `full`, `partial`, `interleave`, `mrope`, `deepseek_v4`, `wan` | `eager`, `liger_kernel`, `torch_npu`, and `triton` where supported; `full` also accepts rank-3 vision layout |
| `swiglu_mlp` | `standard`, `geglu` | `eager`, `liger_kernel` |
| `moe_experts` | `standard`, `gpt_oss` | `eager`, `fused_triton`, `fused_quack`, `deepgemm_fp8` (standard, SM90/SM100), `fused_npu`, `megamoe_npu` (BF16 EP, merged gate/up), `fused_mlu` as supported by the variant |
| `moe_experts_lora` | `independent`, `shared` | `eager`, `fused_triton`, `fused_npu` |
| `cross_entropy_loss` | `standard` | `eager`, `chunk_loss`, `chunk_loss_valid_only` (Ascend NPU), `liger_kernel` |
| `token_logprobs` | `standard` | `eager`, `flash_attn` (GPU Triton cross-entropy), `torch_npu` (Ascend NPU cross-entropy) |
| `load_balancing_loss` | `standard` | `eager`, `triton` |
| `rms_norm_gated`, `causal_conv1d`, `chunk_gated_delta_rule` | `standard` | `eager`, `fla` (CUDA, MLU, NPU), `flash_qla`, `torch_npu`, `triton` (Triton-Ascend), `fla_npu` as supported by the family |
| `gdn_pack_norm` | `standard` | `triton` on Ascend 950. Qwen4-Exp selects it with `fuse_gdn_pack_norm` and `fla_npu` chunk GDN. |
| `dsa_indexer`, `dsa_attention` | `deepseek_v4`, `glm` | `eager`, `tilelang`, `triton`, `cann`, `cudnn`, or `flashmla_cudnn` by variant |
| `mhc` | `pre`, `post`, `head` | `eager`, `tilelang`, `cann` (`head` / `cann` is the eager math) |
| `qsa_attention` | `standard` | `eager`, `tilelang` (NVIDIA CUDA), `torch_npu` (Ascend NPU) |

The NPU `rms_norm_gated/standard/triton` implementation fuses RMSNorm and a
SiLU/sigmoid gate, including input, gate, and norm-weight gradients.
Select it with `model.ops_implementation.rms_norm_gated_implementation: triton`.
It requires Triton-Ascend. Its intermediate rounding differs from `torch_npu`.

Qwen4-Exp preserves grouped Q/K heads for the `flash_qla` and `fla_npu`
chunk GDN backends. AscendC accepts integer V-to-Q/K head ratios from 1 to 4
with `g` and `beta` in V-head space, avoiding Q/K expansion and redundant
normalization. This requires both AscendC GDN entries in fla_npu v26.9.1 or
newer. Recurrent decoding continues to use expanded heads.

The MLU `liger_kernel` rows reuse the CUDA adapters and use
`MluKernelRequirement` with `requires=("liger_kernel",)`: the Cambricon
liger build keeps the upstream `liger_kernel.ops.*` API, and the registry
checks its `__mlu_version__` marker so upstream GPU liger on an MLU host is
never selected.

DeepSeek-V4 `dsa_attention` takes the full-resolution and compressed KV
separately, plus `position_ids` and the compressor's `CompressedCandidates`,
and derives visibility itself rather than reading a dense mask. Each row
expands that contract its own way: `eager`, `tilelang`, and `triton` build explicit
candidate slots, where repeated valid indices participate once per occurrence
and sentinel entries contribute no attention mass, while `cann` passes mask
modes to the kernel. With `return_lse=True`, `eager`, `tilelang`, and `triton` return a
detached base-2 log-sum-exp tensor. The `triton` row is ROCm-only.

Qwen4-Exp can select complete compressed blocks with the Ascend 950
`qsa_indexer/standard/ascendc` row. It consumes rotated queries and pooled,
rotated keys and returns batch-row-relative block starts. The model adds
the incomplete causal tail before calling attention.

Qwen4-Exp `qsa_attention` takes the indexer's compact `[B, S, K]` selection of
global K/V token indices, where `-1` marks an unused slot. The selection
already encodes causality and packed-sample boundaries, so the model computes
it and runs any Ulysses exchange before calling the op. `eager` expands the
selection to a dense mask and is the portable reference. `tilelang` gathers the
selected rows without materializing the quadratic score tensor, which is what
makes 16K-token training feasible. It raises on an attention mask and falls
back to `eager` with a one-time warning for nonzero dropout. Its dK/dV backward
uses KV-owned reduction over sorted reverse CSR tiles instead of floating-point
atomic scatter, at the cost of sorting and a partial-gradient workspace.
`torch_npu` prunes each query chunk's `[lo, hi)` KV interval (128-token
aligned), builds a local boolean mask via `int8` scatter, and calls
`torch_npu.npu_fusion_attention` / `npu_fusion_attention_grad` without forward
replay.

Qwen4-Exp grouped offset RMSNorm has an independent
`rms_norm_grouped_implementation` selection: unset (`null`) inherits
`rms_norm_implementation`, `eager` forces the grouped PyTorch path, and
`triton` selects the Ascend 950/A5 BF16 implementation. Ordinary RMSNorm keeps
its existing selection. `qhc_implementation` independently defaults to `eager`;
its `triton` path includes grouped normalization within QHC, so it does not call
the standalone grouped norm again. QHC projections use native GEMMs, while
Triton handles normalization and elementwise operations in forward and backward.
The fused path requires plain bias-free `nn.Linear` projections, no hooks on
the participating child modules, and no independently FSDP-sharded children.
Both explicit Triton selections require Triton-Ascend and reject unsupported
hardware, including non-950 Ascend devices; missing dependencies and compilation
errors propagate without an eager fallback. See
[op selection](../../docs/design/op_selection.md#qwen4-exp-grouped-rmsnorm-and-qhc)
for configuration and validation limits.

The registry is the source of truth for the exact rows available in a given
revision:

```python
from veomni.ops import OP_REGISTRY

OP_REGISTRY.list_registered("rms_norm", "standard")
OP_REGISTRY.list_available("rms_norm", "standard")
OP_REGISTRY.list_entries("rms_norm", "standard")
```

`list_registered` includes every known implementation. `list_available`
filters those rows using the current device, hardware requirement, and
discoverable optional-module requirements.
`list_entries` returns the complete device-specific rows, including their
descriptions, hardware requirements, and package requirements; an
implementation registered for multiple devices therefore appears more than
once.

FlexAttention is registered for NVIDIA GPUs. Its adapter selects FA4 on SM90+
when supported and otherwise uses Triton. MagiAttention requires NVIDIA SM100+
and is optional; install it with:

```bash
uv sync --extra gpu --extra magi --dev
```

The opt-in `deepgemm_fp8` MoE backend uses native FP8 grouped GEMMs
for forward, input gradients and weight gradients on Hopper and Blackwell SM100.
Its hidden states and weight interface remain BF16; optional FSDP2
`expert_weight_fp8_all_gather` supplies block-quantized expert payloads directly. Routing
weights retain their supplied dtype. Hopper uses a bounded FP32 wgrad workspace; SM100 writes BF16
gradients directly from the FP32 accumulator in the GEMM epilogue. Recomputing
Triton SwiGLU limits temporary storage. See [FP8 MoE training](../../docs/design/deepgemm_fp8_moe.md)
for dependency installation, configuration, precision and distributed coverage.

The common EP combine uses the registered `moe_unpermute/standard` op:
`triton` on NVIDIA GPUs and `eager` elsewhere or in deterministic mode. It accepts routed tokens
`[R,H]`, route weights `[R]`, valid destination indices `[R]`, and the output
token count. The Triton implementation fuses weighting with FP32 scatter
accumulation and computes both token and router-weight gradients without
expanded intermediate tensors. This optimization also applies to BF16 GEMMs.

## Registering an op

Each row provides either:

- a raw `forward` and `backward` pair, from which the registry generates a
  `torch.autograd.Function` wrapper; or
- one opaque `wrapper`, for eager PyTorch or a library API that already owns
  its autograd behavior.

Do not provide both forms for one row.

```python
from veomni.ops import register_op
from veomni.ops.platform import GpuKernelRequirement, NvidiaGpuPlatform

register_op(
    "example",
    "standard",
    "eager",
    description="PyTorch reference implementation of the example operation",
    wrapper=eager_example,
)

register_op(
    "example",
    "standard",
    "triton",
    forward=triton_forward,
    backward=triton_backward,
    description="Triton implementation of the example operation",
    requirement=GpuKernelRequirement(platforms=(NvidiaGpuPlatform(min_cc=80),)),
    requires=("triton",),
)
```

Descriptions identify the implementation source, algorithm, layout, or other
stable semantic differences. Device and compute-capability support belong in
the hardware requirement, while optional import packages belong in `requires`,
so availability metadata cannot drift into the description.

Implementation names identify the implementation source, not the device it
runs on, so no row is named for the `npu` device alone. An Ascend row is named
after what it calls: `torch_npu`, `triton` for vendored Triton-Ascend, `cann`
for the DeepSeek `cann_ops_transformer` backends, `ascendc` for the Qwen4-Exp
QSA indexer and QHC Ascend C kernels, or `fla_npu`. PyTorch math that only runs on NPU is
`eager`. MoE keeps the `fused_npu` name to match the other `fused_*`
group-gemm backends. A library that runs on several devices, such as `fla`,
registers one row per device under its library name.

For a raw pair, `forward` returns `(output, SavedState)`, and `backward`
returns one gradient entry for every positional tensor passed to the generated
wrapper. Tensor inputs must therefore be positional; non-tensor attributes
must be keyword arguments.

```python
from veomni.ops.registry import SavedState


def raw_forward(x, *, scale):
    return x * scale, SavedState((), scale)


def raw_backward(grad_output, saved):
    return (grad_output * saved.metadata,)
```

An explicit non-eager selection never silently falls back. Unknown rows raise
`KeyError`; rows for the wrong device, unmet hardware requirements, or missing
optional packages raise `RuntimeError` during resolution.

## Calling an op from modeling

Models construct a local handle once from `config.ops_config` and call it directly:

```python
from veomni.ops import VeomniOp


rms_norm_impl = config.ops_config.rms_norm_implementation if config is not None else "eager"
self.veomni_rms_norm = VeomniOp("rms_norm", "standard", rms_norm_impl)

hidden_states = self.veomni_rms_norm(hidden_states, self.weight, eps=self.variance_epsilon)
```

`VeomniOp` resolves its row at construction, is interned by the resolved
triple, and always calls the row's wrapper. `models.build_foundation_model`
attaches `ops_implementation` onto the model `PretrainedConfig` (exposed as
`config.ops_config: OpsImplementationConfig`) before constructing the model.
Changing `config.ops_implementation` later does not retarget handles that
already exist.

Unset fields on `OpsImplementationConfig` remain `None`, and
`resolve_op(op, variant, None)` / `VeomniOp(op, variant, None)` selects the
host default for that `(op, variant)` from `OP_REGISTRY.default_impl`: the
first `default=True` row on the active device whose hardware and software
requirements are satisfied, or explicitly `eager` when no default candidate
is available. Registration order only determines priority among available
default candidates. An explicit implementation never falls back when its
requirements are unmet. For example, `rms_norm/unweighted` has no Ascend kernel,
so an unset `rms_norm_implementation` resolves `rms_norm/standard` to
`torch_npu` and `rms_norm/unweighted` to `eager` on NPU.

Consumers read `config.ops_config.<field>` directly. On NPU, `unweighted`
RMSNorm supports only `eager`; an explicit `torch_npu` or deprecated `npu`
selection raises at module construction. Leave the selection unset to use each
variant's device default.

The registered attention `eager` row calls the modeling file's local
`eager_attention_forward` when present. Otherwise it forwards to `veomni_sdpa`,
so modules without local eager math use the same config field without remapping.

Full RoPE's eager and Liger implementations store fixed cos/sin tables in the
query dtype for backward. Forward computation still receives the original
tables. This keeps saved metadata stable when FSDP2 casts vision tables on the
first forward but non-reentrant checkpoint recomputation sees FP32 tables.
Trainable tables continue through the eager path with table gradients.

The registry wrapper is the canonical tensor contract for an op variant;
it is not a collection of model-specific adapters. Transformations that vary
by consumer stay with that consumer. For example:

- causal shifting and sequence-parallel loss reduction live in
  `models/loss_utils/cross_entropy_loss.py`;
- concatenating per-layer router logits and applying attention masks live in
  `models/loss_utils/load_balancing_loss.py`;
- generated model patches construct the appropriate variant and translate
  model-owned parameters into its tensor contract.

## Compound ops

A compound raw op must call another row's raw `forward`/`backward`, not its
autograd wrapper. `compound.py` provides `resolve_inner_op`, `append_inner`,
and `take_inner` so nested `SavedState` tensors and metadata can be flattened
into the outer custom-autograd state.

## Process-wide integrations

The `sdpa` and `veomni_sdpa` attention rows accept ordinary dense attention
masks, while the underlying
[`torch.nn.functional.scaled_dot_product_attention` signature](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
has `attn_mask` and no `cu_seqlens` arguments. `packed_causal_mask`
composes segments into a dense block-diagonal mask for these
implementations. Their attention calls and the VeOmni SDPA mask builder drop
cumulative-length and varlen maximum-length metadata when it describes at most
one segment per batch row, or when the call carries a 3-D/4-D dense mask. When
an `sdpa`, `veomni_sdpa`, `eager` (with `is_causal=False`), or
`veomni_sage_attention` attention call has `attention_mask=None` and
`batch_size == 1` with multiple segments, the wrapper splits `Q/K/V` along
the sequence dimension by the segment lengths derived from `cu_seqlens` (after
any Ulysses gather) and concatenates the per-segment outputs. Multi-segment
metadata with a 2-D mask or `batch_size != 1` raises, as does multi-segment
metadata passed to `sdpa_attention_mask_builder`. Opaque dense masks are not
inspected to infer whether they encode sequence boundaries.

The VeOmni SDPA mask builder only honors causal mask-elision hints for the
canonical causal predicate with equal Q/K lengths and offsets. Bidirectional
elision requires the canonical bidirectional predicate and an explicit hint.
Sliding-window and custom predicates always retain an explicit mask, including
when callers enable skip hints. Transformers still checks padding before any
permitted elision. Eager shape masks always request an explicit mask.

`install.py` contains idempotent process-wide integration only. Currently it
registers VeOmni attention names and mask builders on Transformers registries
and patches the Transformers hub-kernel loader for local FlashAttention
implementations. It is skipped when `MODELING_BACKEND=hf`.

`batch_invariant/` is deliberately separate from `kernels/`: it temporarily
patches ATen implementations through `set_batch_invariant_mode(...)` and is not
selected through `VeomniOp`.

## Tests and further documentation

- Registry and generated-autograd contract: `tests/ops/base/test_op_entry.py`
- Per-family math and hardware behavior: `tests/ops/<family>/`
- Model-facing integration and helpers: `tests/models/`
- User-facing selection and lifecycle: `docs/design/op_selection.md`

When adding a row, test its numerical contract, registration, hardware
requirement, and optional-package requirements. When adding model-specific
argument policy, test it in `tests/models` rather than duplicating it in
the raw-kernel suite.

### GDN projection exchange

Qwen4-Exp, Qwen3.5 and Qwen3.5-MoE automatically coalesce same-dtype Q/K/V,
beta and decay projections before their explicit-group sequence exchange.
Mixed projection dtypes retain five separate collectives without casting.
The packed width retains the key/value head ratio. Peer packets are padded to
512 bytes, then unpadded before interpreting the sequence; backward inverts the
same permutation without rescaling. Output exchange, recurrence and packed
boundaries are unchanged, and existing head-divisibility requirements remain.
No `OpsImplementationConfig` flag is needed for this layout optimization.
