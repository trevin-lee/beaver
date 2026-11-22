"""Optimizers, including Ranger (RAdam + Lookahead) as used for ParT."""

from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn as nn


class Lookahead(torch.optim.Optimizer):
    """Lookahead wrapper (Zhang et al. 2019): every ``k`` steps, slow <- slow + alpha (fast - slow)."""

    def __init__(self, base: torch.optim.Optimizer, k: int = 6, alpha: float = 0.5):
        self.base = base
        self.k = k
        self.alpha = alpha
        self.param_groups = base.param_groups
        self.defaults = base.defaults
        self.state = defaultdict(dict)  # slow weights
        self._step = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = self.base.step(closure)
        self._step += 1
        if self._step % self.k == 0:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None and "slow" not in self.state[p]:
                        continue
                    slow = self.state[p].setdefault("slow", p.detach().clone())
                    slow.add_(p - slow, alpha=self.alpha)
                    p.copy_(slow)
        return loss

    def zero_grad(self, set_to_none: bool = True):
        self.base.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        slow = {
            i: self.state[p]["slow"]
            for i, p in enumerate(self._params())
            if "slow" in self.state[p]
        }
        return {
            "base": self.base.state_dict(),
            "slow": slow,
            "step": self._step,
            "k": self.k,
            "alpha": self.alpha,
        }

    def load_state_dict(self, state):
        self.base.load_state_dict(state["base"])
        params = self._params()
        for i, t in state["slow"].items():
            self.state[params[int(i)]]["slow"] = t.to(params[int(i)].device)
        self._step = state["step"]

    def _params(self):
        return [p for g in self.param_groups for p in g["params"]]

    def __repr__(self):
        return f"Lookahead(k={self.k}, alpha={self.alpha}, base={self.base!r})"


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Split params into decay / no-decay (biases, norms, and the model's no_weight_decay())."""
    core = model.module if hasattr(model, "module") else model
    core = getattr(core, "_orig_mod", core)
    skip = set(core.no_weight_decay()) if hasattr(core, "no_weight_decay") else set()
    decay, no_decay = [], []
    for name, p in core.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name in skip or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def create_optimizer(
    model: nn.Module, name: str, lr: float, weight_decay: float, **kw
) -> torch.optim.Optimizer:
    name = name.lower()
    groups = param_groups(model, weight_decay)
    if name == "ranger":
        base = torch.optim.RAdam(
            groups, lr=lr, betas=kw.get("betas", (0.95, 0.999)), eps=kw.get("eps", 1e-5)
        )
        return Lookahead(base, k=kw.get("k", 6), alpha=kw.get("alpha", 0.5))
    if name == "radam":
        return torch.optim.RAdam(
            groups, lr=lr, betas=kw.get("betas", (0.9, 0.999)), eps=kw.get("eps", 1e-8)
        )
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr)
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=kw.get("betas", (0.9, 0.999)))
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=kw.get("momentum", 0.9))
    raise ValueError(f"Unknown optimizer: {name}")
