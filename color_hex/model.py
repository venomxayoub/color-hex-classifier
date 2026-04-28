from __future__ import annotations

import torch
import torch.nn as nn


class ColorMLP(nn.Module):
    def __init__(
        self,
        *,
        num_classes: int,
        hidden_size: int = 128,
        num_hidden_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        input_size = 3
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            input_size = hidden_size
        layers.append(nn.Linear(input_size, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.net(rgb)

    def num_parameters(self) -> int:
        return sum(param.numel() for param in self.parameters())

