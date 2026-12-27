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

import time
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Union

from tqdm import trange

from ...utils import helper
from ...utils.device import IS_NPU_AVAILABLE
from ...utils.dist_utils import all_reduce
from ...utils.logging import get_logger
from .base import Callback, TrainerState


logger = get_logger(__name__)


if TYPE_CHECKING:
    import torch

    from ..base import BaseTrainer, VeOmniArguments


class MoERouterMonitorCallback(Callback):
    """Monitors MoE expert load distribution and logs heatmaps to wandb.

    Activation is gated only by ``moe_load_balance_monitor_interval > 0``; the
    monitor itself does not require wandb. Logging to wandb is gated by
    ``wandb.enable`` and ``global_rank == 0``.
    """

    def __init__(self, trainer: "BaseTrainer") -> None:
        super().__init__(trainer)
        self.monitor = None

        args: "VeOmniArguments" = self.trainer.args
        if args.train.moe_load_balance_monitor_interval <= 0:
            logger.info_rank0("MoE router monitor disabled (moe_load_balance_monitor_interval=0).")
            return

        config = self.trainer.model.model_config
        if not hasattr(config, "num_experts"):
            logger.warning_rank0(
                "moe_load_balance_monitor_interval > 0 but model config has no 'num_experts'. "
                "MoE router monitor not activated."
            )
            return

        from ...utils.moe_monitor import MoERouterMonitor, set_active_monitor

        # Process groups are read lazily in on_train_begin once the device
        # mesh is guaranteed to be initialized.
        self.monitor = MoERouterMonitor(num_experts=config.num_experts)
        set_active_monitor(self.monitor)
        ps = self.parallel_state
        logger.info_rank0(
            f"MoE router monitor created: num_experts={config.num_experts}, "
            f"interval={args.train.moe_load_balance_monitor_interval}, "
            f"ep_size={ps.ep_size if ps.ep_enabled else 1}"
        )

    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        if self.monitor is None:
            return
        from ...utils.moe_monitor import attach_moe_router_monitor

        # fsdp_group is the dp_sp mesh dim — exactly the set of ranks that
        # hold distinct token slices. EP is intentionally not in this group;
        # see MoERouterMonitor.__init__ docstring.
        self.monitor.dp_group = self.parallel_state.fsdp_group

        attached = attach_moe_router_monitor(self.trainer.model, self.monitor)
        if attached == 0:
            logger.warning_rank0(
                "MoE router monitor: no recognized router modules found in the model. "
                "Disabling monitor. To add support for a new router class, register an "
                "extractor in veomni/utils/moe_monitor.py (see ROUTER_EXTRACTORS)."
            )
            from ...utils.moe_monitor import set_active_monitor

            set_active_monitor(None)
            self.monitor = None
        else:
            logger.info_rank0(f"MoE router monitor: attached to {attached} router module(s).")

    def on_step_end(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        if self.monitor is None or state.global_step % args.train.moe_load_balance_monitor_interval != 0:
            return

        # compute_metrics runs an all-reduce across EP/DP groups, so every rank
        # must call it — but only rank 0 logs.
        metrics = self.monitor.compute_metrics(current_step=state.global_step)
        if not metrics or args.train.global_rank != 0 or not args.train.wandb.enable:
            return

        import wandb

        wandb_metrics = {}
        for k, v in metrics.items():
            if k.endswith("expert_load_heatmap"):
                start, end = self.monitor._last_step_range
                wandb_metrics[k] = wandb.Image(v, caption=f"Steps {start}-{end}")
            else:
                wandb_metrics[k] = v
        wandb.log(wandb_metrics, step=state.global_step)

        start, end = self.monitor._last_step_range
        logger.info_rank0(
            f"Step {state.global_step}: uploaded MoE load balance heatmap "
            f"(steps {start}-{end}), "
            f"max_vio max={metrics['moe/max_vio/max']:.4f} avg={metrics['moe/max_vio/avg']:.4f}, "
            f"min_vio max={metrics['moe/min_vio/max']:.4f} avg={metrics['moe/min_vio/avg']:.4f}, "
            f"avg_vio max={metrics['moe/avg_vio/max']:.4f} avg={metrics['moe/avg_vio/avg']:.4f}."
        )

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        if self.monitor is not None:
            from ...utils.moe_monitor import set_active_monitor

            set_active_monitor(None)
            self.monitor = None
            logger.info_rank0("MoE router monitor disabled.")


class WandbTraceCallback(Callback):
    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        if args.train.global_rank == 0 and args.train.wandb.enable:
            from dataclasses import asdict

            import wandb

            wandb.init(
                project=args.train.wandb.project,
                name=args.train.wandb.name,
                id=args.train.wandb.id,
                resume="allow" if args.train.wandb.id else None,
                config={**asdict(args.model), **asdict(args.data), **asdict(args.train)},
            )

    def on_step_end(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args

        if args.train.global_rank == 0 and args.train.wandb.enable:
            import wandb

            wandb.log(self.trainer.step_env_metrics, step=state.global_step)


class ProfileTraceCallback(Callback):
    _megamoe_profile = None
    _micro_step = None

    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        if args.train.profile.megamoe:
            self._init_megamoe_profile(args)
        if args.train.profile.this_rank:
            self.profiler = helper.create_profiler(
                start_step=args.train.profile.start_step,
                end_step=args.train.profile.end_step,
                trace_dir=args.train.profile.trace_dir,
                record_shapes=args.train.profile.record_shapes,
                profile_memory=args.train.profile.profile_memory,
                with_stack=args.train.profile.with_stack,
                with_modules=args.train.profile.with_modules,
                global_rank=args.train.global_rank,
            )
            self.profiler.start()

    def _init_megamoe_profile(self, args: "VeOmniArguments") -> None:
        profile = args.train.profile
        if not IS_NPU_AVAILABLE or args.model.ops_implementation.moe_implementation != "megamoe_npu":
            raise ValueError("train.profile.megamoe requires moe_implementation=megamoe_npu on Ascend.")
        if not 1 <= profile.start_step < profile.end_step:
            raise ValueError("MegaMoE profiling requires 1 <= start_step < end_step.")
        if profile.megamoe_max_pending_calls < 1:
            raise ValueError("MegaMoE profiling requires megamoe_max_pending_calls > 0.")
        if profile.trace_dir.startswith("hdfs://"):
            raise ValueError("MegaMoE profiling requires a local or mounted trace_dir.")
        if not profile.rank0_only or args.train.global_rank == 0:
            from hyper_multicore.diagnostics.profiler import mega_kernel_profile

            self._megamoe_profile = mega_kernel_profile

    def on_step_begin(self, state: TrainerState, micro_batches=None, **kwargs) -> None:
        profile = self.trainer.args.train.profile
        self._micro_step = None
        if not profile.megamoe or not profile.start_step <= state.global_step < profile.end_step:
            return
        if micro_batches is not None and max(profile.megamoe_micro_step) >= len(micro_batches):
            raise ValueError(
                f"megamoe_micro_step={profile.megamoe_micro_step} is out of range for {len(micro_batches)} microbatches."
            )
        if self._megamoe_profile is not None:
            self._micro_step = 0

    def micro_step_context(self, state: TrainerState):
        """Capture one microbatch, including checkpoint recomputation and backward."""
        if self._micro_step is None:
            return nullcontext()
        train = self.trainer.args.train
        profile = train.profile
        micro_step = self._micro_step
        self._micro_step += 1
        if micro_step not in profile.megamoe_micro_step:
            return nullcontext()

        filename = f"step{state.global_step}_micro{micro_step}_rank{train.global_rank}.json"
        path = Path(profile.trace_dir) / "megamoe" / filename

        def save_trace(profiler):
            profiler.export_chrome_trace(path)
            logger.info("Saved MegaMoE trace to %s", path)

        return self._megamoe_profile(
            on_trace_ready=save_trace,
            detailed_task_names=profile.megamoe_detailed_task_names,
            max_pending_calls=profile.megamoe_max_pending_calls,
        )

    def on_step_end(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        if args.train.profile.this_rank:
            if state.global_step <= args.train.profile.end_step:
                self.profiler.step()

            if state.global_step == args.train.profile.end_step:
                self.profiler.stop()


# Names ``on_step_end`` below publishes into the ``training/`` namespace itself,
# rather than taking from ``loss_dict``. A model's ``aux_metrics`` key that matches
# one of these collides in that namespace even though it does not collide with any
# loss, so ``BaseTrainer.postforward`` rejects them; keeping the set here means it
# is updated next to the code that decides the names.
#
# Both collision directions are silent, which is why they are worth a guard:
# ``total_loss`` is assigned *before* the metrics are merged, so an auxiliary
# metric replaces it and ``training/total_loss`` then reports the metric. So do
# ``avg_effective_len`` and ``avg_sample_seq_len``, which ``EnvironMeter.step``
# emits already prefixed and which the merge at the end of ``on_step_end`` lets
# ``training/`` values win over. ``grad_norm`` and ``lr`` are assigned *after* the
# merge, so they win instead and the auxiliary metric is dropped without a trace.
RESERVED_TRAINING_METRIC_NAMES = frozenset(
    {
        "total_loss",
        "grad_norm",
        "lr",
        "avg_effective_len",
        "avg_sample_seq_len",
    }
)


class EnvironMeterCallback(Callback):
    def __init__(self, trainer: "BaseTrainer") -> None:
        super().__init__(trainer)

        args: "VeOmniArguments" = self.trainer.args
        # LoRA config lives on VeOmniLoraModel, which DDP does not forward.
        module = getattr(trainer.model, "unwrapped_module", None)
        self.lora_config = module.get_lora_config() if hasattr(module, "get_lora_config") else None
        self.freeze_vit = getattr(args.train, "freeze_vit", None) if self.lora_config is None else None
        self.trainer.environ_meter = helper.EnvironMeter(
            config=trainer.model.model_config,
            global_batch_size=args.train.global_batch_size,
            empty_cache_steps=args.train.empty_cache_steps,
            enable_multisource=args.data.enable_multisource,
            dataloader=trainer.train_dataloader,
            data_path=args.data.train_path,
            gc_steps=args.train.gc_steps,
            parallel_state=self.parallel_state,
        )

    def on_step_begin(self, state: TrainerState, micro_batches: List[Dict[str, Any]] = None, **kwargs) -> None:
        for micro_batch in micro_batches:
            self.trainer.environ_meter.add(micro_batch)
        self.start_time = time.time()

    def on_step_end(
        self,
        state: TrainerState,
        loss: float,
        loss_dict: Dict[str, float],
        grad_norm: Union[float, "torch.Tensor"],
        aux_metrics: Dict[str, float] = None,
        **kwargs,
    ) -> None:
        delta_time = time.time() - self.start_time
        step_env_metrics = self.trainer.environ_meter.step(
            delta_time,
            global_step=state.global_step,
            lora_config=self.lora_config,
            freeze_vit=self.freeze_vit,
        )

        step_train_metrics = {
            "total_loss": loss,
        }
        step_train_metrics.update(loss_dict)
        # Auxiliary metrics arrive in their own dict -- they are diagnostics, not
        # part of the objective -- but are published beside the losses, and merged
        # before the reduction below so they are averaged over the FSDP group too.
        # ``BaseTrainer.postforward`` has already rejected any name that would
        # collide here.
        step_train_metrics.update(aux_metrics or {})
        step_train_metrics["grad_norm"] = grad_norm

        # gather training_step_info from all ranks
        step_train_metrics = {
            f"training/{k}": all_reduce(v, group=self.parallel_state.fsdp_group) for k, v in step_train_metrics.items()
        }

        if self.trainer.model.lr_scheduler is not None:
            lr = max(self.trainer.model.lr_scheduler.get_last_lr())
            step_train_metrics["training/lr"] = lr

        step_env_metrics.update(step_train_metrics)

        self.trainer.step_train_metrics = step_train_metrics
        self.trainer.step_env_metrics = step_env_metrics


class TqdmCallback(Callback):
    def on_epoch_begin(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        self.data_loader_tqdm = trange(
            args.train_steps,
            desc=f"Epoch {state.epoch + 1}/{args.train.num_train_epochs}",
            total=args.train_steps,
            initial=self.trainer.start_step,
            disable=args.train.local_rank != 0,
        )

    def on_epoch_end(self, state: TrainerState, **kwargs) -> None:
        self.data_loader_tqdm.close()

    def on_step_end(self, state: TrainerState, **kwargs) -> None:
        postfix = ", ".join(f"{k.split('/', 1)[-1]}: {v:.8g}" for k, v in self.trainer.step_train_metrics.items())
        env_metrics = self.trainer.step_env_metrics or {}
        if "mfu" in env_metrics:
            postfix += (
                f", mfu: {env_metrics['mfu'] * 100:.2f}%, tflops: {env_metrics.get('flops_achieved(T)', 0):.1f}T"
            )
        self.data_loader_tqdm.set_postfix_str(postfix, refresh=False)
        self.data_loader_tqdm.update()
