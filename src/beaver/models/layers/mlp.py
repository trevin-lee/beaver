"""Multi-layer perceptron module."""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Multi-layer perceptron.

    Simple feedforward network with configurable layers.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        dropout: float = 0.0,
        activation: str = "relu",
        output_activation: bool = False,
    ):
        """
        Initialize MLP.

        Args:
            input_dim: Input dimension
            hidden_dims: List of hidden layer dimensions
            output_dim: Output dimension
            dropout: Dropout probability
            activation: Activation function ("relu" or "gelu")
            output_activation: Whether to apply activation to output
        """
        super().__init__()

        act_fn = nn.GELU() if activation == "gelu" else nn.ReLU()

        layers = []
        current_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(current_dim, hidden_dim),
                    act_fn,
                    nn.Dropout(dropout),
                ]
            )
            current_dim = hidden_dim

        layers.append(nn.Linear(current_dim, output_dim))

        if output_activation:
            layers.append(act_fn)

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor

        Returns:
            Output tensor
        """
        return self.mlp(x)
