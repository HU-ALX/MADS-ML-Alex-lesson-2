from __future__ import annotations

from src.helpers.experiment_runner import ModelConfig, TrainingConfig, run_experiment


# ---------------------------------------------------------------------------
# Run name
# ---------------------------------------------------------------------------

RUN_NAME = "conv_pool_depth_dense_size"


# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------

TRAINING = TrainingConfig(
    batchsize=64,
    epochs=3,
    learning_rate=1e-3,

    # Use 100/100 for a quick test.
    # Use None/None for the full experiment.
    train_steps=None,
    valid_steps=None,

    seed=42,
    experiment_name="fashion_mnist_cnn_layer_experiments",
    tracking_dir="mlruns",
    reports_dir="reports",
    plots_dir="plots",
)


# ---------------------------------------------------------------------------
# Model architecture grid
# ---------------------------------------------------------------------------

CONV_VARIANTS = [
    [16],
    [16, 32],
    [16, 32, 64],
]

DENSE_VARIANTS = [
    [64],
    [128],
    [256],
]


MODEL_CONFIGS = []

for conv_channels in CONV_VARIANTS:
    for dense_units in DENSE_VARIANTS:
        conv_depth = len(conv_channels)
        dense_size = dense_units[0]

        MODEL_CONFIGS.append(
            ModelConfig(
                name=f"conv{conv_depth}_dense{dense_size}",
                conv_channels=conv_channels,
                dense_units=dense_units,
                use_batchnorm=False,
                conv_dropout=0.0,
                dense_dropout=0.0,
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