"""Checkpoint management."""

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class CheckpointManager:
    """
    Manages model checkpoints.

    Handles saving/loading model state, optimizer state, and training metadata.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        save_best: bool = True,
        save_last: bool = True,
    ):
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to save checkpoints
            save_best: Whether to save best model
            save_last: Whether to save last model
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_best = save_best
        self.save_last = save_last

        self.best_metric: float | None = None
        self.best_epoch: int | None = None

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        epoch: int,
        metric: float | None = None,
        is_best: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """
        Save checkpoint.

        Args:
            model: Model to save
            optimizer: Optimizer to save
            epoch: Current epoch
            metric: Validation metric
            is_best: Whether this is the best model so far
            metadata: Additional metadata to save

        Returns:
            Path to saved checkpoint
        """
        # Build checkpoint dict
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self._get_state_dict(model),
            "metric": metric,
        }

        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()

        if metadata:
            checkpoint["metadata"] = metadata

        # Save epoch checkpoint
        epoch_path = self.checkpoint_dir / f"epoch_{epoch:04d}.pt"
        torch.save(checkpoint, epoch_path)

        # Save last checkpoint
        if self.save_last:
            last_path = self.checkpoint_dir / "last.pt"
            torch.save(checkpoint, last_path)

        # Save best checkpoint
        if is_best and self.save_best:
            self.best_metric = metric
            self.best_epoch = epoch
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)

            # Save best info
            info = {"epoch": epoch, "metric": metric}
            with open(self.checkpoint_dir / "best_info.json", "w") as f:
                json.dump(info, f)

        return epoch_path

    def load(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        checkpoint: str | Path | None = None,
        load_best: bool = False,
        device: torch.device | str = "cpu",
    ) -> dict[str, Any]:
        """
        Load checkpoint.

        Args:
            model: Model to load weights into
            optimizer: Optimizer to load state into
            checkpoint: Path to checkpoint (or "best", "last", epoch number)
            load_best: Whether to load best checkpoint
            device: Device to load to

        Returns:
            Checkpoint metadata (epoch, metric, etc.)
        """
        # Resolve checkpoint path
        if checkpoint is None or load_best:
            ckpt_path = self.checkpoint_dir / "best.pt"
        elif checkpoint == "last":
            ckpt_path = self.checkpoint_dir / "last.pt"
        elif isinstance(checkpoint, int):
            ckpt_path = self.checkpoint_dir / f"epoch_{checkpoint:04d}.pt"
        else:
            ckpt_path = Path(checkpoint)

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        # Load checkpoint
        ckpt = torch.load(ckpt_path, map_location=device)

        # Load model weights
        model.load_state_dict(ckpt["model_state_dict"])

        # Load optimizer state
        if optimizer is not None and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        return {
            "epoch": ckpt.get("epoch", 0),
            "metric": ckpt.get("metric"),
            "metadata": ckpt.get("metadata", {}),
        }

    def _get_state_dict(self, model: nn.Module) -> dict:
        """Get state dict, handling DataParallel/DDP wrappers."""
        if hasattr(model, "module"):
            return model.module.state_dict()
        return model.state_dict()

    def get_latest_epoch(self) -> int | None:
        """Get the latest saved epoch number."""
        checkpoints = list(self.checkpoint_dir.glob("epoch_*.pt"))
        if not checkpoints:
            return None
        epochs = [int(p.stem.split("_")[1]) for p in checkpoints]
        return max(epochs)
