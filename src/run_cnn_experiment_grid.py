from __future__ import annotations

from src.helpers.experiment_runner import ModelConfig, TrainingConfig, run_experiment


# ---------------------------------------------------------------------------
# Run name
# ---------------------------------------------------------------------------

RUN_NAME = "extreme_cnn_capacity_width_depth"


# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------

TRAINING = TrainingConfig(
    batchsize=128,
    epochs=15,
    learning_rate=1e-3,

    # Use 100/100 only for a quick test.
    # Use None/None for the real experiment.
    train_steps=None,
    valid_steps=None,

    seed=42,
    experiment_name="fashion_mnist_extreme_cnn_capacity",
    tracking_dir="mlruns",
    reports_dir="reports",
    plots_dir="plots",
)


# ---------------------------------------------------------------------------
# Model architecture grid
# ---------------------------------------------------------------------------

DENSE_UNITS = [512]

DEPTH_VARIANTS = [4, 6, 8, 10]

WIDTH_VARIANTS = {
    "large": [64, 128],
    "xlarge": [128, 256],
    "xxlarge": [256, 512],
}


def build_conv_channels(depth: int, base_channels: list[int]) -> list[int]:
    """
    Builds a wider CNN channel layout.

    The first half of the convolutional layers uses the smaller width.
    The second half uses the larger width.

    Example:
        depth=6, base_channels=[128, 256]
        -> [128, 128, 128, 256, 256, 256]
    """

    if depth < 2:
        raise ValueError("depth must be at least 2.")

    first_width = base_channels[0]
    second_width = base_channels[1]

    split_index = depth // 2

    return [first_width] * split_index + [second_width] * (depth - split_index)


def build_pool_layers(depth: int, max_pooling_layers: int = 4) -> list[bool]:
    """
    Controlled pooling pattern.

    Pooling is applied after every second convolutional layer, but the total
    number of pooling layers is capped at 4.

    This is important for Fashion-MNIST because the images are only 28x28.

    Spatial size after pooling:
        28 -> 14 -> 7 -> 3 -> 1

    A fifth pooling layer would make the feature map invalid.
    """

    pool_layers = [False] * depth

    candidate_positions = [
        layer_index
        for layer_index in range(depth)
        if (layer_index + 1) % 2 == 0
    ]

    selected_positions = candidate_positions[:max_pooling_layers]

    for position in selected_positions:
        pool_layers[position] = True

    return pool_layers


MODEL_CONFIGS = []

for width_name, base_channels in WIDTH_VARIANTS.items():
    for depth in DEPTH_VARIANTS:
        conv_channels = build_conv_channels(
            depth=depth,
            base_channels=base_channels,
        )

        pool_layers = build_pool_layers(depth)

        MODEL_CONFIGS.append(
            ModelConfig(
                name=f"width_{width_name}_depth_{depth}_dense512",
                conv_channels=conv_channels,
                dense_units=DENSE_UNITS,
                pool_layers=pool_layers,
                use_batchnorm=True,
                conv_dropout=0.05,
                dense_dropout=0.30,
            )
        )


# ---------------------------------------------------------------------------
# Run experiment
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_experiment(
        run_name=RUN_NAME,
        training=TRAINING,
        model_configs=MODEL_CONFIGS,
    )