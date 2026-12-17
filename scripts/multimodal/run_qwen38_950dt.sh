#!/usr/bin/env bash
# Qwen3.8-Flash-Next SFT on 4 x 8 Ascend 950DT.
# Before launch, load CANN, the QHC custom OPP and HyperMulticore's lib/set_env.bash.
# Share /dev/shm across local ranks (95.37 GiB for the BF16 PLE table plus headroom).
# Set HCCL_SOCKET_IFNAME and GLOO_SOCKET_IFNAME in the cluster environment if needed.
# Run on each node with NODE_RANK=0..3 and a shared, job-specific OUTPUT directory.
#   export MODEL=/path/to/checkpoint DATA=/path/to/sharegpt4v OUTPUT=/path/to/run
#   MASTER_ADDR=host0 NODE_RANK=0 bash scripts/multimodal/run_qwen38_950dt.sh
# Append VeOmni overrides such as --train.max_steps=20 or --train.wandb.enable=false.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
config="$root/configs/multimodal/qwen4_exp/qwen38_flash_next_950dt.yaml"
: "${MODEL:?Set MODEL to the checkpoint path}" "${DATA:?Set DATA to the training data path}"
: "${OUTPUT:?Set OUTPUT to a shared job directory}" "${MASTER_ADDR:?Set MASTER_ADDR to node 0}"
node_rank="${NODE_RANK:-${RANK:?Set NODE_RANK or RANK to the node index}}"
[[ "$node_rank" =~ ^[0-3]$ ]] || { echo "Expected node rank 0..3" >&2; exit 2; }

export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-7200}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export NPU_CPU_AFFINITY_ENABLE="${NPU_CPU_AFFINITY_ENABLE:-true}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True,pin_memory_expandable_segments:True}"
export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-2}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
# activation_lanes requires HyperMulticore build 1065f23e. Set VEOMNI_MEGAMOE_TUNING='{}' for upstream defaults.
tuning='{"activation_lanes":32,"dispatch_mode":"pull","apply_probs_before_fc2":true}'
export VEOMNI_MEGAMOE_TUNING="${VEOMNI_MEGAMOE_TUNING:-$tuning}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-$OUTPUT/wandb}"
mkdir -p "$OUTPUT/logs" "$WANDB_DIR"

profile_args=()
if [[ "${PROFILE_ENABLE:-false}" == true ]]; then
    trace_dir="${PROFILE_TRACE_DIR:-$OUTPUT/profiling}"
    mkdir -p "$trace_dir"
    profile_args=(
        --train.profile.enable=true
        --train.profile.start_step="${PROFILE_START_STEP:-1}"
        --train.profile.end_step="${PROFILE_END_STEP:-10}"
        --train.profile.trace_dir="$trace_dir"
        --train.profile.with_stack="${PROFILE_WITH_STACK:-true}"
        --train.profile.profile_memory="${PROFILE_PROFILE_MEMORY:-false}"
        --train.profile.rank0_only="${PROFILE_RANK0_ONLY:-true}"
    )
fi

torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$node_rank" \
    --rdzv_endpoint="$MASTER_ADDR:${MASTER_PORT:-29500}" \
    "$root/tasks/train_vlm.py" "$config" \
    --model.model_path="$MODEL" --data.train_path="$DATA" \
    --train.checkpoint.output_dir="$OUTPUT/checkpoints" \
    "${profile_args[@]}" "$@" 2>&1 | tee "$OUTPUT/logs/node${node_rank}.log"
