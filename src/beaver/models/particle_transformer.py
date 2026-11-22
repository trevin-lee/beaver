"""Particle Transformer (ParT), v1 architecture.

Paper: "Particle Transformer for Jet Tagging", Qu, Li, Qian (2022), arXiv:2202.03772.

Ported from weaver-core (MIT License, Copyright (c) 2020 Huilin Qu):
https://github.com/hqucms/weaver-core/blob/main/weaver/nn/model/ParticleTransformer.py
Only the v1 configuration (LayerNorm, GELU, post-attn/post-fc norms, per-head and
residual scaling, class-attention aggregation) is kept. Layout is batch-first and
attention uses ``F.scaled_dot_product_attention``.
"""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_model

# ---------------------------------------------------------------------------
# Lorentz-vector helpers. x: (N, 4, ...) with dim 1 = (px, py, pz, E)
# ---------------------------------------------------------------------------


def delta_phi(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def to_pt2(x: torch.Tensor, eps: float | None = 1e-8) -> torch.Tensor:
    pt2 = x[:, :2].square().sum(dim=1, keepdim=True)
    return pt2.clamp(min=eps) if eps is not None else pt2


def to_m2(x: torch.Tensor, eps: float | None = 1e-8) -> torch.Tensor:
    m2 = x[:, 3:4].square() - x[:, :3].square().sum(dim=1, keepdim=True)
    return m2.clamp(min=eps) if eps is not None else m2


def to_ptrapphi(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    px, py, pz, energy = x.split((1, 1, 1, 1), dim=1)
    pt = torch.sqrt(to_pt2(x, eps=None))
    rapidity = 0.5 * torch.log(1 + (2 * pz) / (energy - pz).clamp(min=1e-20))
    phi = torch.atan2(py, px)
    return pt, rapidity, phi


def pairwise_lv_fts(
    xi: torch.Tensor, xj: torch.Tensor, num_outputs: int = 4, eps: float = 1e-8
) -> torch.Tensor:
    """ParT pairwise features: ln kT, ln z, ln dR, ln m^2 (first ``num_outputs``)."""
    pti, rapi, phii = to_ptrapphi(xi)
    ptj, rapj, phij = to_ptrapphi(xj)
    delta = ((rapi - rapj) ** 2 + delta_phi(phii, phij) ** 2).sqrt()
    lndelta = torch.log(delta.clamp(min=eps))
    if num_outputs == 1:
        return lndelta
    ptmin = torch.minimum(pti, ptj)
    lnkt = torch.log((ptmin * delta).clamp(min=eps))
    lnz = torch.log((ptmin / (pti + ptj).clamp(min=eps)).clamp(min=eps))
    outputs = [lnkt, lnz, lndelta]
    if num_outputs > 3:
        outputs.append(torch.log(to_m2(xi + xj, eps=eps)))
    if num_outputs > 4:
        raise ValueError("pairwise_lv_fts supports at most 4 outputs")
    return torch.cat(outputs, dim=1)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class SequenceTrimmer(nn.Module):
    """Drop trailing padded positions.

    During training, randomly keeps a length at the (0.9..1.02)-quantile of the
    particle multiplicity in the batch, after shuffling real particles; in eval,
    trims to the longest real sequence. Requires padding to be at the end.
    """

    def __init__(
        self,
        enabled: bool = False,
        target: tuple[float, float] = (0.9, 1.02),
        warmup_steps: int = 5,
    ):
        super().__init__()
        self.enabled = enabled
        self.target = target
        self.warmup_steps = warmup_steps
        self.register_buffer("_counter", torch.zeros(1, dtype=torch.long), persistent=False)

    def forward(self, x, v=None, mask=None):
        # x: (N, C, P); v: (N, 4, P); mask: (N, 1, P), real = 1
        if mask is None:
            mask = torch.ones_like(x[:, :1])
        mask = mask.bool()
        if not self.enabled:
            return x, v, mask
        if int(self._counter) < self.warmup_steps:
            self._counter.add_(1)
            return x, v, mask

        seq_len = mask.size(-1)
        num_particles = mask.sum(dim=-1)
        if self.training:
            q = torch.empty(1, device=mask.device).uniform_(*self.target).clamp_(max=1)
            maxlen = torch.quantile(num_particles.float(), q).long()
            rand = torch.rand_like(mask.float())
            rand.masked_fill_(~mask, -1)
            perm = rand.argsort(dim=-1, descending=True)  # (N, 1, P)
            mask = torch.gather(mask, -1, perm)
            x = torch.gather(x, -1, perm.expand_as(x))
            if v is not None:
                v = torch.gather(v, -1, perm.expand_as(v))
        else:
            maxlen = num_particles.max()
        maxlen = int(maxlen.clamp(min=1))
        if maxlen < seq_len:
            mask = mask[:, :, :maxlen]
            x = x[:, :, :maxlen]
            if v is not None:
                v = v[:, :, :maxlen]
        return x, v, mask


class Embed(nn.Module):
    """Per-particle embedding: BatchNorm over inputs, then (LayerNorm, Linear, act) per dim."""

    def __init__(
        self,
        input_dim: int,
        dims: list[int],
        normalize_input: bool = True,
        activation: str = "gelu",
    ):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(input_dim) if normalize_input else None
        layers: list[nn.Module] = []
        for dim in dims:
            layers += [nn.LayerNorm(input_dim), nn.Linear(input_dim, dim), _act(activation)]
            input_dim = dim
        self.embed = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, P) -> (N, P, D)
        if self.input_bn is not None:
            x = self.input_bn(x)
        return self.embed(x.transpose(1, 2).contiguous())


class PairEmbed(nn.Module):
    """Embed pairwise Lorentz-invariant features into a per-head attention bias.

    Training/eval with a mask computes features only for real (i<=j) pairs
    ("sparse"); otherwise all lower-triangular pairs of the padded sequence.
    """

    def __init__(
        self,
        pairwise_lv_dim: int,
        dims: list[int],
        remove_self_pair: bool = False,
        use_pre_activation_pair: bool = True,
        normalize_input: bool = True,
        activation: str = "gelu",
        eps: float = 1e-8,
        sparse: bool = True,
        for_onnx: bool = False,
    ):
        super().__init__()
        self.pairwise_lv_dim = pairwise_lv_dim
        self.remove_self_pair = remove_self_pair
        self.sparse = sparse and not for_onnx
        self.for_onnx = for_onnx
        self.out_dim = dims[-1]
        self.pairwise_lv_fts = partial(pairwise_lv_fts, num_outputs=pairwise_lv_dim, eps=eps)
        input_dim = pairwise_lv_dim
        layers: list[nn.Module] = [nn.BatchNorm1d(input_dim)] if normalize_input else []
        for dim in dims:
            layers += [nn.Conv1d(input_dim, dim, 1), nn.BatchNorm1d(dim), _act(activation)]
            input_dim = dim
        if use_pre_activation_pair:
            layers = layers[:-1]
        self.embed = nn.Sequential(*layers)

    def forward(self, v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # v: (N, 4, P); mask: (N, 1, P) bool -> (N, out_dim, P, P)
        batch_size, _, seq_len = v.shape
        offset = -1 if self.remove_self_pair else 0
        if self.for_onnx:
            # full P x P grid: no index ops, so it traces to ONNX with a dynamic sequence length
            fts = self.pairwise_lv_fts(v.unsqueeze(-1), v.unsqueeze(-2))  # (N, C, P, P)
            if self.remove_self_pair:
                fts = fts * (1 - torch.eye(seq_len, device=v.device, dtype=fts.dtype))
            y = self.embed(fts.flatten(2))  # (N, out_dim, P*P)
            return y.view(batch_size, self.out_dim, seq_len, seq_len)
        if self.sparse and mask is not None:
            pair_mask = (mask.unsqueeze(-1) & mask.unsqueeze(-2)).float().tril(offset)  # (N,1,P,P)
            i0, _, i2, i3 = pair_mask.nonzero(as_tuple=True)
            xi = v[i0, :, i2].T.unsqueeze(0)  # (1, 4, E)
            xj = v[i0, :, i3].T.unsqueeze(0)
            elements = self.embed(self.pairwise_lv_fts(xi, xj)).squeeze(0).T  # (E, out_dim)
            y = v.new_zeros(batch_size, seq_len, seq_len, self.out_dim, dtype=elements.dtype)
            y[i0, i2, i3, :] = elements
            y[i0, i3, i2, :] = elements
            return y.permute(0, 3, 1, 2).contiguous()
        i, j = torch.tril_indices(seq_len, seq_len, offset=offset, device=v.device)
        elements = self.embed(self.pairwise_lv_fts(v[:, :, i], v[:, :, j]))  # (N, out_dim, E)
        y = elements.new_zeros(batch_size, self.out_dim, seq_len, seq_len)
        y[:, :, i, j] = elements
        y[:, :, j, i] = elements
        return y


class Attention(nn.Module):
    """Multi-head attention (batch-first) on top of ``scaled_dot_product_attention``."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.in_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None):
        # query: (N, T, D); key/value: (N, S, D)
        # key_padding_mask: (N, S) bool, True = ignore; attn_mask: (N, H, T, S) float bias
        bsz, tgt_len, _ = query.shape
        src_len = key.size(1)
        w_q, w_k, w_v = self.in_proj.weight.chunk(3)
        b_q, b_k, b_v = self.in_proj.bias.chunk(3)
        q = (
            F.linear(query, w_q, b_q)
            .view(bsz, tgt_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            F.linear(key, w_k, b_k)
            .view(bsz, src_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            F.linear(value, w_v, b_v)
            .view(bsz, src_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        bias = None
        if key_padding_mask is not None:
            bias = torch.zeros(bsz, 1, 1, src_len, dtype=q.dtype, device=q.device)
            bias = bias.masked_fill(key_padding_mask.view(bsz, 1, 1, src_len), float("-inf"))
        if attn_mask is not None:
            attn_mask = attn_mask.to(q.dtype)
            bias = attn_mask if bias is None else attn_mask + bias

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(bsz, tgt_len, self.embed_dim)
        return self.out_proj(out)


class Block(nn.Module):
    """ParT v1 block (NormFormer-style extra norms and learnable head/residual scales)."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 8,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        activation_dropout: float = 0.1,
        activation: str = "gelu",
        scale_attn: bool = True,
        scale_fc: bool = True,
        scale_heads: bool = True,
        scale_resids: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.ffn_dim = embed_dim * ffn_ratio

        self.pre_attn_norm = nn.LayerNorm(embed_dim)
        self.attn = Attention(embed_dim, num_heads, dropout=attn_dropout)
        self.post_attn_norm = nn.LayerNorm(embed_dim) if scale_attn else nn.Identity()
        self.dropout = nn.Dropout(dropout)

        self.pre_fc_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, self.ffn_dim)
        self.act = _act(activation)
        self.act_dropout = nn.Dropout(activation_dropout)
        self.post_fc_norm = nn.LayerNorm(self.ffn_dim) if scale_fc else nn.Identity()
        self.fc2 = nn.Linear(self.ffn_dim, embed_dim)

        self.c_attn = nn.Parameter(torch.ones(num_heads)) if scale_heads else None
        self.w_resid = nn.Parameter(torch.ones(embed_dim)) if scale_resids else None

    def forward(self, x, x_cls=None, padding_mask=None, attn_mask=None):
        # x: (N, P, D); x_cls: (N, 1, D); padding_mask: (N, P) True = padded
        if x_cls is not None:
            # class attention (CaiT): the class token attends to [cls, particles]
            if padding_mask is not None:
                padding_mask = torch.cat(
                    (torch.zeros_like(padding_mask[:, :1]), padding_mask), dim=1
                )
            residual = x_cls
            u = self.pre_attn_norm(torch.cat((x_cls, x), dim=1))
            x = self.attn(x_cls, u, u, key_padding_mask=padding_mask)
        else:
            residual = x
            x = self.pre_attn_norm(x)
            x = self.attn(x, x, x, key_padding_mask=padding_mask, attn_mask=attn_mask)

        if self.c_attn is not None:
            bsz, tgt_len, _ = x.shape
            x = (
                x.view(bsz, tgt_len, self.num_heads, self.head_dim) * self.c_attn.view(1, 1, -1, 1)
            ).reshape(bsz, tgt_len, self.embed_dim)
        x = self.dropout(self.post_attn_norm(x))
        x = x + residual

        residual = x
        x = self.act_dropout(self.act(self.fc1(self.pre_fc_norm(x))))
        x = self.dropout(self.fc2(self.post_fc_norm(x)))
        if self.w_resid is not None:
            residual = self.w_resid * residual
        return x + residual


def _act(name: str) -> nn.Module:
    return nn.GELU() if name == "gelu" else nn.ReLU()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@register_model("particle_transformer")
class ParticleTransformer(nn.Module):
    """Particle Transformer.

    forward(x, v=None, mask=None):
        x: (N, C, P) particle features
        v: (N, 4, P) particle 4-vectors (px, py, pz, E) for the pairwise bias
        mask: (N, 1, P) 1 for real particles, 0 for padding
    """

    # default data-group binding for beaver configs (forward arg -> input group)
    default_inputs = {"x": "pf_features", "v": "pf_vectors", "mask": "pf_mask"}

    def __init__(
        self,
        input_dim: int,
        num_classes: int | None = None,
        pair_input_dim: int = 4,
        remove_self_pair: bool = False,
        use_pre_activation_pair: bool = False,
        embed_dims: list[int] = (128, 512, 128),
        pair_embed_dims: list[int] | None = (64, 64, 64),
        pair_embed_sparse: bool = True,
        num_heads: int = 8,
        num_layers: int = 8,
        num_cls_layers: int = 2,
        block_params: dict | None = None,
        cls_block_params: dict | None = None,
        fc_params: list | None = (),
        activation: str = "gelu",
        trim: bool = True,
        for_inference: bool = False,
    ):
        super().__init__()
        self.for_inference = for_inference
        embed_dims = list(embed_dims)
        embed_dim = embed_dims[-1] if embed_dims else input_dim

        default_cfg = dict(
            embed_dim=embed_dim,
            num_heads=num_heads,
            ffn_ratio=4,
            dropout=0.1,
            attn_dropout=0.1,
            activation_dropout=0.1,
            activation=activation,
            scale_attn=True,
            scale_fc=True,
            scale_heads=True,
            scale_resids=True,
        )
        cfg_block = {**default_cfg, **(block_params or {})}
        cfg_cls_block = {**default_cfg, "dropout": 0, "attn_dropout": 0, "activation_dropout": 0}
        cfg_cls_block.update(cls_block_params or {})

        self.trimmer = SequenceTrimmer(enabled=trim and not for_inference)
        self.embed = Embed(input_dim, embed_dims, activation=activation) if embed_dims else None
        self.pair_embed = (
            PairEmbed(
                pair_input_dim,
                [*pair_embed_dims, cfg_block["num_heads"]],
                remove_self_pair=remove_self_pair,
                use_pre_activation_pair=use_pre_activation_pair,
                activation=activation,
                sparse=pair_embed_sparse,
                for_onnx=for_inference,
            )
            if pair_embed_dims is not None and pair_input_dim > 0
            else None
        )
        self.blocks = nn.ModuleList([Block(**cfg_block) for _ in range(num_layers)])
        self.cls_blocks = nn.ModuleList([Block(**cfg_cls_block) for _ in range(num_cls_layers)])
        self.norm = nn.LayerNorm(embed_dim)

        if fc_params is not None and num_classes is not None:
            fcs: list[nn.Module] = []
            in_dim = embed_dim
            for out_dim, drop_rate in fc_params:
                fcs.append(
                    nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(drop_rate))
                )
                in_dim = out_dim
            fcs.append(nn.Linear(in_dim, num_classes))
            self.fc: nn.Module | None = nn.Sequential(*fcs)
        else:
            self.fc = None

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def no_weight_decay(self) -> set[str]:
        return {"cls_token"}

    def forward(
        self, x: torch.Tensor, v: torch.Tensor | None = None, mask: torch.Tensor | None = None
    ):
        with torch.no_grad():
            x, v, mask = self.trimmer(x, v, mask)
            padding_mask = ~mask.squeeze(1)  # (N, P) True = padded

        h = self.embed(x) if self.embed is not None else x.transpose(1, 2)
        h = h.masked_fill(padding_mask.unsqueeze(-1), 0)  # (N, P, D)

        attn_mask = None
        if v is not None and self.pair_embed is not None:
            attn_mask = self.pair_embed(v, mask=mask)  # (N, H, P, P)

        for block in self.blocks:
            h = block(h, padding_mask=padding_mask, attn_mask=attn_mask)

        cls_tokens = self.cls_token.expand(h.size(0), -1, -1)
        for block in self.cls_blocks:
            cls_tokens = block(h, x_cls=cls_tokens, padding_mask=padding_mask)
        x_cls = self.norm(cls_tokens.squeeze(1))

        if self.fc is None:
            return x_cls
        out = self.fc(x_cls)
        if self.for_inference:
            out = torch.softmax(out, dim=1)
        return out
