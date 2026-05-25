from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    """
    Reusable convolution block.

    Order:
        Conv2d -> optional BatchNorm2d -> ReLU -> optional MaxPool2d -> optional Dropout2d

    This keeps the layer logic separate from the main experiment script.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        use_batchnorm: bool = False,
        use_pooling: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []

        layers.append(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding,
            )
        )

        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))

        layers.append(nn.ReLU())

        if use_pooling:
            layers.append(nn.MaxPool2d(kernel_size=2))

        if dropout > 0:
            layers.append(nn.Dropout2d(p=dropout))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DenseBlock(nn.Module):
    """
    Reusable fully connected block.

    Order:
        Linear -> optional BatchNorm1d -> ReLU -> optional Dropout
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        use_batchnorm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []

        layers.append(nn.Linear(in_features, out_features))

        if use_batchnorm:
            layers.append(nn.BatchNorm1d(out_features))

        layers.append(nn.ReLU())

        if dropout > 0:
            layers.append(nn.Dropout(p=dropout))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)