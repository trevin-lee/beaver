"""Training loop: input binding, AMP, DDP, step-based epochs, resumable checkpoints."""

from __future__ import annotations

import math
import random
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from beaver.config.train_config import TrainConfig
from beaver.data.loader import ThreadedLoader
from beaver.distributed.context import DistributedContext
from beaver.tracking.null_tracker import NullTracker
from beaver.tracking.tracker import Tracker

from .checkpoint import CheckpointManager, unwrap
from .metrics import classification_metrics
from .optim import create_optimizer
from .scheduler import get_scheduler

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class Trainer:
    """Trains ``model`` whose forward arguments are bound to data groups by ``input_map``."""

    def __init__(
        self,
        model: nn.Module,
        config: TrainConfig,
        input_map: dict[str, str],
        class_names: list[str] | None = None,
        tracker: Tracker | None = None,
        ctx: DistributedContext | None = None,
    ):
        self.config = config
        self.input_map = dict(input_map)
        self.class_names = class_names
        self.tracker = tracker or NullTracker()
        self.ctx = ctx or DistributedContext.from_env()
        self.device = self.ctx.device

        if config.seed is not None:
            seed = config.seed + self.ctx.rank
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.model = model.to(self.device)
        self.optimizer = create_optimizer(
            self.model, config.optimizer, config.learning_rate, config.weight_decay
        )
        if self.ctx.is_distributed:
            self.model = nn.parallel.DistributedDataParallel(
                self.model, device_ids=[self.ctx.local_rank] if self.device.type == "cuda" else None
            )
        if config.compile_model:
            self.model = torch.compile(self.model)

        self.amp_dtype = _DTYPES[config.precision]
        self.use_amp = config.precision != "fp32"
        self.scaler = torch.amp.GradScaler(self.device.type) if config.precision == "fp16" else None
        self.ckpt = CheckpointManager(config.checkpoint_dir, save_best=config.save_best)
        self.loss_fn: nn.Module = nn.CrossEntropyLoss()
        self.scheduler = None
        self.epoch = 0
        self.global_step = 0
        self.best_metric: float | None = None

    # ------------------------------------------------------------------ helpers
    def _forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        kwargs = {
            arg: inputs[grp].to(self.device, non_blocking=True)
            for arg, grp in self.input_map.items()
        }
        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            return self.model(**kwargs)

    def _loader(self, dataset, persistent: bool):
        if self.config.loader == "threads":
            return ThreadedLoader(
                dataset, prefetch=4 * self.config.prefetch_factor, pin_memory=self.config.pin_memory
            )
        nw = self.config.num_workers
        return DataLoader(
            dataset,
            batch_size=None,
            num_workers=nw,
            pin_memory=self.config.pin_memory and self.device.type == "cuda",
            persistent_workers=persistent and nw > 0,
            prefetch_factor=self.config.prefetch_factor if nw > 0 else None,
        )

    def _steps_per_epoch(self, dataset) -> int:
        per_step = self.config.batch_size * self.ctx.world_size
        if self.config.samples_per_epoch:
            return max(1, self.config.samples_per_epoch // per_step)
        return max(1, dataset.num_entries() // per_step)

    def _all_have(self, ok: bool) -> bool:
        """True iff every rank has a batch (keeps DDP ranks in lock-step)."""
        if not self.ctx.is_distributed:
            return ok
        flag = torch.tensor([1 if ok else 0], device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())

    def _is_better(self, value: float) -> bool:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return False
        if self.best_metric is None:
            return True
        lower = self.config.best_metric == "loss"
        return value < self.best_metric if lower else value > self.best_metric

    # --------------------------------------------------------------------- fit
    def fit(self, train_dataset, val_dataset=None) -> dict[str, list]:
        cfg = self.config
        steps_per_epoch = self._steps_per_epoch(train_dataset)
        self.scheduler = get_scheduler(
            self.optimizer,
            cfg.scheduler,
            cfg.epochs,
            steps_per_epoch,
            cfg.warmup_steps,
            cfg.warmup_ratio,
        )

        start_epoch = 0
        last = self.ckpt.resolve("last")
        if cfg.resume and last.exists():
            state = self.ckpt.load(
                self.model,
                self.optimizer,
                "last",
                self.scheduler,
                self.scaler,
                self.device,
                restore_rng=True,
            )
            start_epoch = state["epoch"] + 1
            self.global_step = state["global_step"] or 0
            self.best_metric = state["best_metric"]
            if self.ctx.is_main:
                print(f"Resumed from {last} at epoch {start_epoch} (step {self.global_step})")

        infinite = cfg.samples_per_epoch is not None
        train_dataset.infinite = infinite
        train_dataset.set_epoch(start_epoch)
        train_loader = self._loader(train_dataset, persistent=infinite)
        train_iter = iter(train_loader) if infinite else None

        if self.ctx.is_main:
            n_params = sum(p.numel() for p in unwrap(self.model).parameters())
            print(
                f"Model parameters: {n_params:,} | steps/epoch: {steps_per_epoch} | world size: {self.ctx.world_size}"
            )
            self.tracker.log_params(
                {**cfg.model_dump(), "num_params": n_params, "steps_per_epoch": steps_per_epoch}
            )

        history: dict[str, list] = {"train_loss": [], "val_loss": [], "val_metrics": []}
        for epoch in range(start_epoch, cfg.epochs):
            self.epoch = epoch
            if not infinite:
                train_dataset.set_epoch(epoch)
                train_iter = iter(train_loader)
            t0 = time.time()
            train_loss, n_steps = self._train_epoch(
                train_iter, steps_per_epoch if infinite else None
            )
            dt = time.time() - t0
            history["train_loss"].append(train_loss)

            val_loss, metrics = None, {}
            if val_dataset is not None:
                val_loss, metrics, _ = self.evaluate(
                    val_dataset, max_samples=cfg.samples_per_epoch_val
                )
                history["val_loss"].append(val_loss)
                history["val_metrics"].append(metrics)

            sel = metrics.get(cfg.best_metric, val_loss) if cfg.best_metric != "loss" else val_loss
            if sel is None:
                sel = train_loss if cfg.best_metric == "loss" else None
            is_best = self._is_better(sel)
            if is_best:
                self.best_metric = sel

            if self.ctx.is_main:
                self.ckpt.save(
                    self.model,
                    self.optimizer,
                    epoch,
                    metric=sel,
                    is_best=is_best,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    global_step=self.global_step,
                    best_metric=self.best_metric,
                    save_epoch=(epoch + 1) % cfg.save_every == 0,
                )
                log = {
                    "train/loss": train_loss,
                    "train/samples_per_sec": n_steps
                    * cfg.batch_size
                    * self.ctx.world_size
                    / max(dt, 1e-9),
                }
                if val_loss is not None:
                    log["val/loss"] = val_loss
                    log.update({f"val/{k}": v for k, v in metrics.items()})
                self.tracker.log_metrics(log, step=epoch)
                msg = f"Epoch {epoch + 1}/{cfg.epochs} train_loss={train_loss:.4f} ({log['train/samples_per_sec']:.0f} jets/s)"
                if val_loss is not None:
                    msg += f" val_loss={val_loss:.4f} acc={metrics.get('accuracy', float('nan')):.4f} auc={metrics.get('auc', float('nan')):.4f}"
                print(msg + (" *" if is_best else ""), flush=True)
            self.ctx.barrier()

        if self.ctx.is_main:
            self.tracker.set_status("completed")
            self.tracker.finish()
        return history

    def _train_epoch(self, train_iter, max_steps: int | None) -> tuple[float, int]:
        self.model.train()
        total, steps = 0.0, 0
        pbar = tqdm(
            total=max_steps,
            disable=not self.ctx.is_main,
            desc=f"Epoch {self.epoch + 1}",
            mininterval=5,
        )
        while max_steps is None or steps < max_steps:
            batch = next(train_iter, None)
            if not self._all_have(batch is not None):
                break
            inputs, label, _ = batch
            label = label.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            out = self._forward(inputs)
            loss = self.loss_fn(out.float(), label)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
            else:
                loss.backward()
            if self.config.gradient_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.scheduler.step()

            lv = loss.item()
            total += lv
            steps += 1
            self.global_step += 1
            pbar.update(1)
            if self.ctx.is_main and self.global_step % self.config.log_every == 0:
                pbar.set_postfix(loss=f"{lv:.4f}", lr=f"{self.scheduler.get_last_lr()[0]:.2e}")
                self.tracker.log_metric("train/step_loss", lv, self.global_step)
                self.tracker.log_metric(
                    "train/lr", self.scheduler.get_last_lr()[0], self.global_step
                )
        pbar.close()
        return total / max(1, steps), steps

    # ---------------------------------------------------------------- evaluate
    @torch.no_grad()
    def evaluate(self, dataset, max_samples: int | None = None, gather: bool = True):
        """Returns (mean loss, metrics, {"probs", "label", "observers"}) over all ranks."""
        self.model.eval()
        dataset.infinite = False
        max_steps = None
        if max_samples:
            max_steps = max(1, max_samples // (self.config.batch_size * self.ctx.world_size))
        loss_sum, n = 0.0, 0
        probs, labels, obs = [], [], {}
        for step, (inputs, label, observers) in enumerate(self._loader(dataset, persistent=False)):
            if max_steps is not None and step >= max_steps:
                break
            label = label.to(self.device, non_blocking=True)
            out = self._forward(inputs).float()
            loss_sum += self.loss_fn(out, label).item() * len(label)
            n += len(label)
            probs.append(torch.softmax(out, dim=1).cpu().numpy())
            labels.append(label.cpu().numpy())
            for k, v in observers.items():
                obs.setdefault(k, []).append(np.asarray(v))

        k = len(self.class_names) if self.class_names else 2
        local = {
            "probs": np.concatenate(probs) if probs else np.zeros((0, k), np.float32),
            "label": np.concatenate(labels) if labels else np.zeros(0, np.int64),
            "observers": {key: np.concatenate(v) for key, v in obs.items()},
            "loss_sum": loss_sum,
            "n": n,
        }
        if gather and self.ctx.is_distributed:
            parts: list[Any] = [None] * self.ctx.world_size
            dist.all_gather_object(parts, local)
            local = {
                "probs": np.concatenate([p["probs"] for p in parts]),
                "label": np.concatenate([p["label"] for p in parts]),
                "observers": {
                    key: np.concatenate([p["observers"][key] for p in parts])
                    for key in local["observers"]
                },
                "loss_sum": sum(p["loss_sum"] for p in parts),
                "n": sum(p["n"] for p in parts),
            }
        mean_loss = local["loss_sum"] / max(1, local["n"])
        metrics = (
            classification_metrics(local["label"], local["probs"], self.class_names)
            if local["n"]
            else {}
        )
        return mean_loss, metrics, {k: local[k] for k in ("probs", "label", "observers")}
