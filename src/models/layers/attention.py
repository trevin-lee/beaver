"""Attention layers."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention layer.

    Standard transformer attention with optional attention bias.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        """
        Initialize multi-head attention.

        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            bias: Whether to use bias in projections
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (seq_len, batch, embed_dim)
            attn_mask: Attention bias of shape (batch * num_heads, seq_len, seq_len)
            key_padding_mask: Padding mask of shape (batch, seq_len), True = ignore

        Returns:
            Output tensor of shape (seq_len, batch, embed_dim)
        """
        seq_len, batch_size, _ = x.shape

        # Project Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape for multi-head attention
        # (seq_len, batch, embed) -> (batch, num_heads, seq_len, head_dim)
        q = q.view(seq_len, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k = k.view(seq_len, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        v = v.view(seq_len, batch_size, self.num_heads, self.head_dim).permute(1, 2, 0, 3)

        # Attention scores
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Add attention bias if provided
        if attn_mask is not None:
            attn_mask = attn_mask.view(batch_size, self.num_heads, seq_len, seq_len)
            attn = attn + attn_mask

        # Apply padding mask
        if key_padding_mask is not None:
            # (batch, seq_len) -> (batch, 1, 1, seq_len)
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(mask, float("-inf"))

        # Softmax and dropout
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = torch.matmul(attn, v)

        # Reshape back
        out = out.permute(2, 0, 1, 3).contiguous().view(seq_len, batch_size, self.embed_dim)

        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """
    Transformer encoder block.

    Consists of multi-head attention followed by feedforward network,
    with pre-norm LayerNorm and residual connections.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        activation: str = "gelu",
    ):
        """
        Initialize transformer block.

        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            ffn_ratio: FFN hidden dimension ratio
            dropout: Dropout probability
            attn_dropout: Attention dropout probability
            activation: Activation function
        """
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=attn_dropout,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        ffn_dim = embed_dim * ffn_ratio
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (seq_len, batch, embed_dim)
            attn_mask: Attention bias
            key_padding_mask: Padding mask

        Returns:
            Output tensor of shape (seq_len, batch, embed_dim)
        """
        # Self-attention with pre-norm
        residual = x
        x = self.norm1(x)
        x = self.attn(x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        x = self.dropout1(x)
        x = residual + x

        # FFN with pre-norm
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = self.dropout2(x)
        x = residual + x

        return x
