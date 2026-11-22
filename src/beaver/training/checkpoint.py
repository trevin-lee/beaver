"""Checkpoint management with full, resumable training state."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def unwrap(model: nn.Module) -> nn.Module:
    model = model.module if hasattr(model, "module") else model
    return getattr(model, "_orig_mod", model)


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class CheckpointManager:
    """Saves ``last.pt`` (every epoch), ``epoch_XXXX.pt`` and ``best.pt``."""

    def __init__(self, checkpoint_dir: str | Path, save_best: bool = True, save_last: bool = True):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_best = save_best
        self.save_last = save_last

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        epoch: int,
        metric: float | None = None,
        is_best: bool = False,
        scheduler=None,
        scaler=None,
        global_step: int = 0,
        best_metric: float | None = None,
        metadata: dict[str, Any] | None = None,
        save_epoch: bool = True,
    ) -> Path:
        ckpt = {
            "epoch": epoch,
            "global_step": global_step,
            "metric": metric,
            "best_metric": best_metric,
            "model_state_dict": unwrap(model).state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "metadata": metadata or {},
        }
        path = self.checkpoint_dir / f"epoch_{epoch:04d}.pt"
        if save_epoch:
            _atomic_save(ckpt, path)
        if self.save_last:
            _atomic_save(ckpt, self.checkpoint_dir / "last.pt")
        if is_best and self.save_best:
            _atomic_save(ckpt, self.checkpoint_dir / "best.pt")
            with open(self.checkpoint_dir / "best_info.json", "w") as f:
                json.dump({"epoch": epoch, "metric": metric}, f)
        return path

    def resolve(self, checkpoint: str | int | Path | None = "best") -> Path:
        if checkpoint in (None, "best"):
            return self.checkpoint_dir / "best.pt"
        if checkpoint == "last":
            return self.checkpoint_dir / "last.pt"
        if isinstance(checkpoint, int):
            return self.checkpoint_dir / f"epoch_{checkpoint:04d}.pt"
        return Path(checkpoint)

    def load(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        checkpoint: str | int | Path | None = "best",
        scheduler=None,
        scaler=None,
        device: torch.device | str = "cpu",
        restore_rng: bool = False,
        load_best: bool = False,
    ) -> dict[str, Any]:
        path = self.resolve("best" if load_best else checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        ckpt = torch.load(path, map_location=device, weights_only=False)
        unwrap(model).load_state_dict(ckpt["model_state_dict"])
        if optimizer is not None and ckpt.get("optimizer_state_dict"):
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if restore_rng and ckpt.get("rng"):
            r = ckpt["rng"]
            random.setstate(r["python"])
            np.random.set_state(r["numpy"])
            torch.set_rng_state(r["torch"].cpu())
            if r.get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([t.cpu() for t in r["cuda"]])
        return {
            k: ckpt.get(k) for k in ("epoch", "global_step", "metric", "best_metric", "metadata")
        }

    def get_latest_epoch(self) -> int | None:
        epochs = [int(p.stem.split("_")[1]) for p in self.checkpoint_dir.glob("epoch_*.pt")]
        return max(epochs) if epochs else None
