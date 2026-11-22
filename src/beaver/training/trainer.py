"""Main trainer class."""

from typing import Any

import torch
import torch.nn as nn
from beaver.config.train_config import TrainConfig
from beaver.data.collate import collate_fn
from beaver.distributed.context import DistributedContext
from beaver.tracking.null_tracker import NullTracker
from beaver.tracking.tracker import Tracker
from torch.utils.data import DataLoader
from tqdm import tqdm

from .checkpoint import CheckpointManager
from .scheduler import get_scheduler


class Trainer:
    """
    Main trainer class for Beaver.

    Handles the training loop, validation, checkpointing, and logging.
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainConfig,
        tracker: Tracker | None = None,
    ):
        """
        Initialize trainer.

        Args:
            model: Model to train
            config: Training configuration
            tracker: Experiment tracker (optional)
        """
        self.config = config
        self.tracker = tracker or NullTracker()

        # Setup distributed context
        self.ctx = DistributedContext.from_env()
        self.device = self.ctx.device

        # Move model to device
        self.model = model.to(self.device)

        # Wrap model for distributed training
        if self.ctx.is_distributed:
            self.model = nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
            self.model = nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.ctx.local_rank],
                output_device=self.ctx.local_rank,
            )

        # Compile model if requested
        if config.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)

        # Checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=config.checkpoint_dir,
            save_best=config.save_best,
        )

        # Setup optimizer
        self.optimizer = self._create_optimizer()

        # Gradient scaler for mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if config.mixed_precision else None

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_metric = float("inf")

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer from config."""
        opt_name = self.config.optimizer.lower()
        params = self.model.parameters()

        if opt_name == "adam":
            return torch.optim.Adam(
                params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        elif opt_name == "adamw":
            return torch.optim.AdamW(
                params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        elif opt_name == "sgd":
            return torch.optim.SGD(
                params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                momentum=0.9,
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")

    def fit(
        self,
        train_dataset,
        val_dataset=None,
        loss_fn: nn.Module | None = None,
    ) -> dict[str, Any]:
        """
        Train the model.

        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset (optional)
            loss_fn: Loss function (default: CrossEntropyLoss)

        Returns:
            Training history
        """
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
            collate_fn=collate_fn,
        )

        val_loader = None
        if val_dataset is not None:
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size,
                num_workers=self.config.num_workers,
                pin_memory=self.config.pin_memory,
                collate_fn=collate_fn,
            )

        # Default loss function
        if loss_fn is None:
            loss_fn = nn.CrossEntropyLoss()
        loss_fn = loss_fn.to(self.device)

        # Create scheduler
        steps_per_epoch = len(train_loader) if hasattr(train_loader, "__len__") else 1000
        scheduler = get_scheduler(
            optimizer=self.optimizer,
            scheduler_type=self.config.scheduler,
            num_epochs=self.config.epochs,
            steps_per_epoch=steps_per_epoch,
            warmup_steps=self.config.warmup_steps,
            warmup_ratio=self.config.warmup_ratio,
        )

        # Log config
        if self.ctx.is_main:
            self.tracker.log_params(self.config.model_dump())

        # Training loop
        history = {"train_loss": [], "val_loss": [], "val_acc": []}

        for epoch in range(self.config.epochs):
            self.epoch = epoch

            # Train epoch
            train_loss = self._train_epoch(train_loader, loss_fn, scheduler)
            history["train_loss"].append(train_loss)

            # Validate
            val_loss = None
            val_acc = None
            if val_loader is not None:
                val_loss, val_acc = self._validate(val_loader, loss_fn)
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)

            # Check if best
            metric = val_loss if val_loss is not None else train_loss
            is_best = metric < self.best_metric
            if is_best:
                self.best_metric = metric

            # Save checkpoint (main process only)
            if self.ctx.is_main and (epoch + 1) % self.config.save_every == 0:
                self.checkpoint_manager.save(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    metric=metric,
                    is_best=is_best,
                )

            # Log epoch metrics
            if self.ctx.is_main:
                self.tracker.log_metrics(
                    {
                        "epoch": epoch,
                        "train/loss": train_loss,
                        **({"val/loss": val_loss, "val/accuracy": val_acc} if val_loss else {}),
                    },
                    step=epoch,
                )

                # Print progress
                msg = f"Epoch {epoch + 1}/{self.config.epochs} - train_loss: {train_loss:.4f}"
                if val_loss is not None:
                    msg += f" - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}"
                if is_best:
                    msg += " *"
                print(msg)

            # Synchronize
            self.ctx.barrier()

        # Finish tracking
        if self.ctx.is_main:
            self.tracker.set_status("completed")
            self.tracker.finish()

        return history

    def _train_epoch(
        self,
        train_loader: DataLoader,
        loss_fn: nn.Module,
        scheduler,
    ) -> float:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, disable=not self.ctx.is_main, desc=f"Epoch {self.epoch + 1}")

        for batch in pbar:
            inputs, labels, _ = batch

            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            label = labels["_label_"].to(self.device)

            # Forward pass
            self.optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=self.config.mixed_precision):
                # Get first input group for model
                x = list(inputs.values())[0]
                v = inputs.get("pf_vectors")  # Optional 4-vectors
                mask = inputs.get("pf_mask")  # Optional mask

                output = self.model(x, v=v, mask=mask)
                loss = loss_fn(output, label)

            # Backward pass
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if self.config.gradient_clip:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.gradient_clip,
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.config.gradient_clip:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.gradient_clip,
                    )
                self.optimizer.step()

            # Update scheduler
            if scheduler is not None:
                scheduler.step()

            # Update stats
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1

            # Update progress bar
            pbar.set_postfix({"loss": loss.item()})

            # Log step metrics
            if self.ctx.is_main and self.global_step % self.config.log_every == 0:
                self.tracker.log_metric("train/step_loss", loss.item(), self.global_step)
                if scheduler is not None:
                    self.tracker.log_metric(
                        "train/lr", scheduler.get_last_lr()[0], self.global_step
                    )

        return total_loss / max(1, num_batches)

    @torch.no_grad()
    def _validate(
        self,
        val_loader: DataLoader,
        loss_fn: nn.Module,
    ) -> tuple[float, float]:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in tqdm(val_loader, disable=not self.ctx.is_main, desc="Validating"):
            inputs, labels, _ = batch

            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            label = labels["_label_"].to(self.device)

            # Forward pass
            x = list(inputs.values())[0]
            v = inputs.get("pf_vectors")
            mask = inputs.get("pf_mask")

            output = self.model(x, v=v, mask=mask)
            loss = loss_fn(output, label)

            # Update stats
            total_loss += loss.item() * label.size(0)
            pred = output.argmax(dim=1)
            correct += (pred == label).sum().item()
            total += label.size(0)

        # Aggregate across processes
        if self.ctx.is_distributed:
            total_loss_t = torch.tensor(total_loss, device=self.device)
            correct_t = torch.tensor(correct, device=self.device)
            total_t = torch.tensor(total, device=self.device)

            self.ctx.all_reduce(total_loss_t)
            self.ctx.all_reduce(correct_t)
            self.ctx.all_reduce(total_t)

            total_loss = total_loss_t.item()
            correct = correct_t.item()
            total = total_t.item()

        avg_loss = total_loss / max(1, total)
        accuracy = correct / max(1, total)

        return avg_loss, accuracy
