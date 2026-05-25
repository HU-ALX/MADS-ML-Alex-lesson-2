from __future__ import annotations

import torch
from torch import nn

from src.layers.blocks import ConvBlock, DenseBlock


class CNNClassifier(nn.Module):
    """
    Configurable CNN for Fashion-MNIST.

    Input shape:
        batch_size x 1 x 28 x 28

    Output shape:
        batch_size x 10

    The model is built from configuration lists:

        conv_channels=[16, 32, 64]
        pool_layers=[False, True, True]
        dense_units=[128]

    This means:
        ConvBlock 1: 1  -> 16 channels, no pooling
        ConvBlock 2: 16 -> 32 channels, with pooling
        ConvBlock 3: 32 -> 64 channels, with pooling
        DenseBlock: flattened CNN output -> 128 units
        Output layer: 128 -> 10 classes

    The convolution blocks are stored in nn.ModuleList so the number of
    convolutional layers can be used as a hyperparameter.
    """

    def __init__(
        self,
        conv_channels: list[int],
        dense_units: list[int],
        pool_layers: list[bool] | None = None,
        num_classes: int = 10,
        use_batchnorm: bool = False,
        conv_dropout: float = 0.0,
        dense_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if len(conv_channels) == 0:
            raise ValueError("conv_channels must contain at least one convolutional layer.")

        if len(dense_units) == 0:
            raise ValueError("dense_units must contain at least one dense layer.")

        if pool_layers is None:
            pool_layers = [True] * len(conv_channels)

        if len(pool_layers) != len(conv_channels):
            raise ValueError(
                "pool_layers must have the same length as conv_channels. "
                f"Got pool_layers={pool_layers} and conv_channels={conv_channels}."
            )

        self.conv_channels = conv_channels
        self.dense_units = dense_units
        self.pool_layers = pool_layers
        self.num_classes = num_classes
        self.use_batchnorm = use_batchnorm
        self.conv_dropout = conv_dropout
        self.dense_dropout = dense_dropout

        self.conv_layers = nn.ModuleList()

        in_channels = 1

        for layer_index, out_channels in enumerate(conv_channels):
            self.conv_layers.append(
                ConvBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                    use_batchnorm=use_batchnorm,
                    use_pooling=pool_layers[layer_index],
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

        A dummy batch is passed through the convolutional layers. The model is
        temporarily put in eval mode so BatchNorm does not fail when the spatial
        size becomes very small, such as 1x1.
        """

        was_training = self.training

        self.eval()

        with torch.no_grad():
            dummy = torch.zeros(2, 1, 28, 28)

            for layer in self.conv_layers:
                dummy = layer(dummy)

            flatten_size = dummy.flatten(start_dim=1).shape[1]

        if was_training:
            self.train()

        return flatten_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass.

        Data flow:
            image batch
            -> convolutional blocks
            -> flatten
            -> dense blocks
            -> output logits
        """

        for layer in self.conv_layers:
            x = layer(x)

        x = torch.flatten(x, start_dim=1)

        for layer in self.dense_layers:
            x = layer(x)

        logits = self.output_layer(x)

        return logits