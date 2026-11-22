"""Particle Transformer model."""

import torch
import torch.nn as nn

from .layers.attention import TransformerBlock
from .layers.embed import Embed, PairEmbed
from .registry import register_model


@register_model("particle_transformer")
class ParticleTransformer(nn.Module):
    """
    Particle Transformer for jet tagging.

    Based on "Particle Transformer for Jet Tagging" (https://arxiv.org/abs/2202.03772)
    """

    def __init__(
        self,
        input_dim: int = 7,
        num_classes: int = 10,
        pair_input_dim: int = 4,
        embed_dims: list[int] | None = None,
        pair_embed_dims: list[int] | None = None,
        num_heads: int = 8,
        num_layers: int = 8,
        num_cls_layers: int = 2,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        activation: str = "gelu",
        fc_dims: list[int] | None = None,
        **kwargs,
    ):
        """
        Initialize Particle Transformer.

        Args:
            input_dim: Input feature dimension per particle
            num_classes: Number of output classes
            pair_input_dim: Dimension of 4-vectors for pairwise features (4 = px,py,pz,E)
            embed_dims: Embedding layer dimensions
            pair_embed_dims: Pairwise embedding dimensions
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            num_cls_layers: Number of class-attention layers
            ffn_ratio: FFN hidden dimension ratio
            dropout: Dropout probability
            attn_dropout: Attention dropout probability
            activation: Activation function
            fc_dims: Final classifier hidden dimensions
        """
        super().__init__()

        embed_dims = embed_dims or [128, 512, 128]
        pair_embed_dims = pair_embed_dims or [64, 64, 64]
        fc_dims = fc_dims or [256, 128]

        embed_dim = embed_dims[-1]

        # Input embedding
        self.embed = Embed(
            input_dim=input_dim,
            embed_dims=embed_dims,
            normalize_input=True,
            activation=activation,
        )

        # Pairwise embedding for attention bias
        self.pair_embed = (
            PairEmbed(
                input_dim=pair_input_dim,
                embed_dims=pair_embed_dims,
                num_heads=num_heads,
                normalize_input=True,
                activation=activation,
            )
            if pair_input_dim > 0
            else None
        )

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    activation=activation,
                )
                for _ in range(num_layers)
            ]
        )

        # Class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Class attention blocks
        self.cls_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    dropout=0.0,  # No dropout in class attention
                    attn_dropout=0.0,
                    activation=activation,
                )
                for _ in range(num_cls_layers)
            ]
        )

        # Final layer norm
        self.norm = nn.LayerNorm(embed_dim)

        # Classifier
        fc_layers = []
        current_dim = embed_dim
        for dim in fc_dims:
            fc_layers.extend(
                [
                    nn.Linear(current_dim, dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            current_dim = dim
        fc_layers.append(nn.Linear(current_dim, num_classes))
        self.fc = nn.Sequential(*fc_layers)

    def forward(
        self,
        x: torch.Tensor,
        v: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Particle features of shape (batch, features, seq_len)
            v: 4-vectors of shape (batch, 4, seq_len) [px, py, pz, E]
            mask: Padding mask of shape (batch, 1, seq_len) or (batch, seq_len)
                  True = real particle, False = padding

        Returns:
            Class logits of shape (batch, num_classes)
        """
        batch_size = x.size(0)

        # Compute attention bias from pairwise features
        attn_mask = None
        if v is not None and self.pair_embed is not None:
            attn_mask = self.pair_embed(v)

        # Embed input
        x = self.embed(x)  # (seq_len, batch, embed_dim)

        # Create padding mask for attention
        key_padding_mask = None
        if mask is not None:
            if mask.dim() == 3:
                mask = mask.squeeze(1)  # (batch, seq_len)
            key_padding_mask = ~mask  # True = ignore

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)

        # Class token attention
        cls_tokens = self.cls_token.expand(-1, batch_size, -1)  # (1, batch, embed_dim)

        for block in self.cls_blocks:
            # Extend padding mask for class token
            cls_padding_mask = None
            if key_padding_mask is not None:
                cls_pad = torch.zeros(batch_size, 1, dtype=torch.bool, device=x.device)
                cls_padding_mask = torch.cat([cls_pad, key_padding_mask], dim=1)

            # Only query with class token
            cls_tokens = block.attn(
                block.norm1(cls_tokens),
                attn_mask=None,
                key_padding_mask=cls_padding_mask,
            )

        # Final norm and classifier
        x_cls = self.norm(cls_tokens).squeeze(0)  # (batch, embed_dim)
        return self.fc(x_cls)
