from __future__ import annotations

import torch
from torch import nn

from src.layers.blocks import ConvBlock, DenseBlock


class CNNClassifier(nn.Module):
    """
    Configurable CNN for Fashion-MNIST.

    Input:
        batch_size x 1 x 28 x 28

    Output:
        batch_size x 10
    """

    def __init__(
        self,
        conv_channels: list[int],
        dense_units: list[int],
        num_classes: int = 10,
        use_batchnorm: bool = False,
        conv_dropout: float = 0.0,
        dense_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.conv_channels = conv_channels
        self.dense_units = dense_units
        self.num_classes = num_classes
        self.use_batchnorm = use_batchnorm
        self.conv_dropout = conv_dropout
        self.dense_dropout = dense_dropout

        self.conv_layers = nn.ModuleList()

        in_channels = 1

        for out_channels in conv_channels:
            self.conv_layers.append(
                ConvBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    use_batchnorm=use_batchnorm,
                    use_pooling=True,
                    dropout=conv_dropout,
                )
            )
            in_channels = out_channels

        flatten_size = self._calculate_flatten_size()

        self.dense_layers = nn.ModuleList()

        in_features = flatten_size

        for out_features in dense_units:
            self.dense_layers.append(
                DenseBlock(
                    in_features=in_features,
                    out_features=out_features,
                    use_batchnorm=use_batchnorm,
                    dropout=dense_dropout,
                )
            )
            in_features = out_features

        self.output_layer = nn.Linear(in_features, num_classes)

    def _calculate_flatten_size(self) -> int:
        """
        Calculates the number of features after the convolutional blocks.

        This avoids manually calculating image sizes after Conv2d and MaxPool2d.
        """

        with torch.no_grad():
            dummy = torch.zeros(1, 1, 28, 28)

            for layer in self.conv_layers:
                dummy = layer(dummy)

            return dummy.view(1, -1).shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.conv_layers:
            x = layer(x)

        x = torch.flatten(x, start_dim=1)

        for layer in self.dense_layers:
            x = layer(x)

        logits = self.output_layer(x)

        return logits