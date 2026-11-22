"""ParticleNet model."""

import torch
import torch.nn as nn

from .registry import register_model


@register_model("particle_net")
class ParticleNet(nn.Module):
    """
    ParticleNet for jet tagging.

    Based on "ParticleNet: Jet Tagging via Particle Clouds"
    (https://arxiv.org/abs/1902.08570)

    Simplified implementation using EdgeConv blocks.
    """

    def __init__(
        self,
        input_dim: int = 7,
        num_classes: int = 10,
        conv_dims: list[list[int]] | None = None,
        fc_dims: list[int] | None = None,
        k: int = 16,
        dropout: float = 0.1,
        **kwargs,
    ):
        """
        Initialize ParticleNet.

        Args:
            input_dim: Input feature dimension per particle
            num_classes: Number of output classes
            conv_dims: EdgeConv layer dimensions [[c1, c2], [c3, c4], ...]
            fc_dims: Classifier hidden dimensions
            k: Number of nearest neighbors
            dropout: Dropout probability
        """
        super().__init__()

        conv_dims = conv_dims or [[64, 64, 64], [128, 128, 128], [256, 256, 256]]
        fc_dims = fc_dims or [256]

        self.k = k

        # EdgeConv blocks
        self.edge_convs = nn.ModuleList()
        current_dim = input_dim

        for layer_dims in conv_dims:
            self.edge_convs.append(EdgeConvBlock(current_dim, layer_dims, k=k))
            current_dim = layer_dims[-1]

        # Global pooling output dimension
        pool_dim = sum(dims[-1] for dims in conv_dims)

        # Classifier
        fc_layers = []
        current_dim = pool_dim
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
            v: Not used (for API compatibility)
            mask: Padding mask of shape (batch, 1, seq_len) or (batch, seq_len)

        Returns:
            Class logits of shape (batch, num_classes)
        """
        # x: (batch, features, num_particles)
        features = []

        for edge_conv in self.edge_convs:
            x = edge_conv(x)
            features.append(x)

        # Global average pooling over particles
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1)
            pooled = []
            for feat in features:
                # Mask and average
                masked_feat = feat * mask
                pooled.append(masked_feat.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1))
        else:
            pooled = [feat.mean(dim=-1) for feat in features]

        # Concatenate all scales
        x = torch.cat(pooled, dim=1)

        return self.fc(x)


class EdgeConvBlock(nn.Module):
    """EdgeConv block for ParticleNet."""

    def __init__(self, input_dim: int, layer_dims: list[int], k: int = 16):
        """
        Initialize EdgeConv block.

        Args:
            input_dim: Input feature dimension
            layer_dims: MLP dimensions
            k: Number of nearest neighbors
        """
        super().__init__()

        self.k = k

        # Edge feature MLP
        layers = []
        current_dim = input_dim * 2  # Concatenate center and neighbor features
        for dim in layer_dims:
            layers.extend(
                [
                    nn.Conv2d(current_dim, dim, 1),
                    nn.BatchNorm2d(dim),
                    nn.ReLU(),
                ]
            )
            current_dim = dim
        self.mlp = nn.Sequential(*layers)

        # Shortcut
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(input_dim, layer_dims[-1], 1),
                nn.BatchNorm1d(layer_dims[-1]),
            )
            if input_dim != layer_dims[-1]
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Features of shape (batch, features, num_particles)

        Returns:
            Output features of shape (batch, out_features, num_particles)
        """
        batch_size, num_features, num_particles = x.shape

        # Find k nearest neighbors based on spatial coordinates (first 2-3 features)
        # For simplicity, use first 2 features as spatial coordinates
        coords = x[:, :2, :].transpose(1, 2)  # (batch, num_particles, 2)

        # Compute pairwise distances
        dist = torch.cdist(coords, coords)  # (batch, num_particles, num_particles)

        # Get k nearest neighbors (excluding self)
        _, idx = dist.topk(self.k + 1, dim=-1, largest=False)
        idx = idx[:, :, 1:]  # Remove self, shape: (batch, num_particles, k)

        # Gather neighbor features
        idx_expanded = idx.unsqueeze(1).expand(-1, num_features, -1, -1)
        neighbors = torch.gather(
            x.unsqueeze(-1).expand(-1, -1, -1, num_particles),
            dim=2,
            index=idx_expanded,
        )  # (batch, features, num_particles, k)

        # Edge features: concatenate center and (neighbor - center)
        x_center = x.unsqueeze(-1).expand(-1, -1, -1, self.k)
        edge_features = torch.cat([x_center, neighbors - x_center], dim=1)

        # Apply MLP
        edge_features = self.mlp(edge_features)

        # Aggregate (max pooling over neighbors)
        x_out = edge_features.max(dim=-1)[0]

        # Add shortcut
        x_out = x_out + self.shortcut(x)

        return x_out
