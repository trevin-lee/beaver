"""Embedding layers for particle data."""

import math

import torch
import torch.nn as nn


class Embed(nn.Module):
    """
    Embedding layer for input features.

    Applies BatchNorm, then a series of Linear -> LayerNorm -> GELU blocks.
    """

    def __init__(
        self,
        input_dim: int,
        embed_dims: list[int],
        normalize_input: bool = True,
        activation: str = "gelu",
    ):
        """
        Initialize embedding layer.

        Args:
            input_dim: Input feature dimension
            embed_dims: List of hidden dimensions
            normalize_input: Whether to apply BatchNorm to input
            activation: Activation function ("gelu" or "relu")
        """
        super().__init__()

        self.input_bn = nn.BatchNorm1d(input_dim) if normalize_input else None

        layers = []
        for dim in embed_dims:
            layers.extend(
                [
                    nn.LayerNorm(input_dim),
                    nn.Linear(input_dim, dim),
                    nn.GELU() if activation == "gelu" else nn.ReLU(),
                ]
            )
            input_dim = dim

        self.embed = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, features, seq_len)

        Returns:
            Embedded tensor of shape (seq_len, batch, embed_dim)
        """
        if self.input_bn is not None:
            x = self.input_bn(x)
            x = x.permute(2, 0, 1).contiguous()  # (seq_len, batch, features)
        else:
            x = x.permute(2, 0, 1).contiguous()

        return self.embed(x)


class PairEmbed(nn.Module):
    """
    Pairwise embedding for particle interactions.

    Computes pairwise features from 4-vectors and embeds them.
    """

    def __init__(
        self,
        input_dim: int,
        embed_dims: list[int],
        num_heads: int = 8,
        normalize_input: bool = True,
        activation: str = "gelu",
    ):
        """
        Initialize pairwise embedding.

        Args:
            input_dim: Input 4-vector dimension (typically 4: px, py, pz, E)
            embed_dims: List of hidden dimensions
            num_heads: Number of attention heads (output dimension)
            normalize_input: Whether to normalize input
            activation: Activation function
        """
        super().__init__()

        self.num_heads = num_heads
        pairwise_dim = 4  # kt, z, delta_r, m2

        layers = []
        if normalize_input:
            layers.append(nn.BatchNorm1d(pairwise_dim))

        current_dim = pairwise_dim
        for dim in embed_dims:
            layers.extend(
                [
                    nn.Conv1d(current_dim, dim, 1),
                    nn.BatchNorm1d(dim),
                    nn.GELU() if activation == "gelu" else nn.ReLU(),
                ]
            )
            current_dim = dim

        # Final projection to num_heads
        layers.append(nn.Conv1d(current_dim, num_heads, 1))

        self.embed = nn.Sequential(*layers)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        """
        Compute pairwise embeddings.

        Args:
            v: 4-vectors of shape (batch, 4, seq_len) [px, py, pz, E]

        Returns:
            Pairwise attention bias of shape (batch * num_heads, seq_len, seq_len)
        """
        batch_size, _, seq_len = v.shape

        # Compute pairwise features
        pair_fts = self._compute_pairwise(v)  # (batch, 4, seq_len, seq_len)

        # Flatten for Conv1d
        pair_fts = pair_fts.view(batch_size, 4, -1)  # (batch, 4, seq_len^2)

        # Embed
        out = self.embed(pair_fts)  # (batch, num_heads, seq_len^2)

        # Reshape back
        out = out.view(batch_size, self.num_heads, seq_len, seq_len)

        # Flatten batch and heads for attention
        return out.view(-1, seq_len, seq_len)

    def _compute_pairwise(self, v: torch.Tensor) -> torch.Tensor:
        """Compute pairwise physics features."""
        eps = 1e-8
        px, py, pz, e = v.split(1, dim=1)

        # pt, rapidity, phi
        pt = torch.sqrt(px**2 + py**2 + eps)
        rapidity = 0.5 * torch.log((e + pz + eps) / (e - pz + eps))
        phi = torch.atan2(py, px)

        # Pairwise differences
        # Shape: (batch, 1, seq_len, seq_len)
        delta_rap = rapidity.unsqueeze(-1) - rapidity.unsqueeze(-2)
        delta_phi = self._delta_phi(phi.unsqueeze(-1), phi.unsqueeze(-2))
        delta_r = torch.sqrt(delta_rap**2 + delta_phi**2 + eps)

        # kt = min(pt_i, pt_j) * delta_r
        pt_i = pt.unsqueeze(-1)
        pt_j = pt.unsqueeze(-2)
        kt = torch.minimum(pt_i, pt_j) * delta_r

        # z = min(pt) / (pt_i + pt_j)
        z = torch.minimum(pt_i, pt_j) / (pt_i + pt_j + eps)

        # Invariant mass squared
        e_sum = e.unsqueeze(-1) + e.unsqueeze(-2)
        px_sum = px.unsqueeze(-1) + px.unsqueeze(-2)
        py_sum = py.unsqueeze(-1) + py.unsqueeze(-2)
        pz_sum = pz.unsqueeze(-1) + pz.unsqueeze(-2)
        m2 = e_sum**2 - px_sum**2 - py_sum**2 - pz_sum**2

        # Log transform (safe)
        ln_kt = torch.log(kt.clamp(min=eps))
        ln_z = torch.log(z.clamp(min=eps))
        ln_delta_r = torch.log(delta_r.clamp(min=eps))
        ln_m2 = torch.log(m2.clamp(min=eps))

        # Stack: (batch, 4, seq_len, seq_len)
        return torch.cat([ln_kt, ln_z, ln_delta_r, ln_m2], dim=1)

    @staticmethod
    def _delta_phi(phi1: torch.Tensor, phi2: torch.Tensor) -> torch.Tensor:
        """Compute delta phi with wraparound."""
        dphi = phi1 - phi2
        return (dphi + math.pi) % (2 * math.pi) - math.pi
