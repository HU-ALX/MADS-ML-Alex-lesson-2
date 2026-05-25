from __future__ import annotations

from src.helpers.experiment_runner import ModelConfig, TrainingConfig, run_experiment


# ---------------------------------------------------------------------------
# Run name
# ---------------------------------------------------------------------------

# Change this to give the run a readable name in MLflow.
# A timestamp is automatically added.
#
# Example:
# RUN_NAME = "dropout_batchnorm_test"
#
# If empty or None, the run will be called:
# unnamed_run_YYYYMMDD_HHMMSS

RUN_NAME = "cnn_layer_experiment"


# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------

TRAINING = TrainingConfig(
    batchsize=64,
    epochs=3,
    learning_rate=1e-3,

    # Use None for full dataset.
    # Use small numbers for a quick test, for example 100.
    train_steps=None,
    valid_steps=None,

    seed=42,
    experiment_name="fashion_mnist_cnn_layer_experiments",
    tracking_dir="mlruns",
    reports_dir="reports",
    plots_dir="plots",
)


# ---------------------------------------------------------------------------
# Model architectures
# ---------------------------------------------------------------------------

MODEL_CONFIGS = [
    ModelConfig(
        name="cnn_small_no_regularization",
        conv_channels=[16, 32],
        dense_units=[128],
        use_batchnorm=False,
        conv_dropout=0.0,
        dense_dropout=0.0,
    ),
    ModelConfig(
        name="cnn_small_dropout",
        conv_channels=[16, 32],
        dense_units=[128],
        use_batchnorm=False,
        conv_dropout=0.10,
        dense_dropout=0.30,
    ),
    ModelConfig(
        name="cnn_small_batchnorm",
        conv_channels=[16, 32],
        dense_units=[128],
        use_batchnorm=True,
        conv_dropout=0.0,
        dense_dropout=0.0,
    ),
    ModelConfig(
        name="cnn_small_batchnorm_dropout",
        conv_channels=[16, 32],
        dense_units=[128],
        use_batchnorm=True,
        conv_dropout=0.10,
        dense_dropout=0.30,
    ),
    ModelConfig(
        name="cnn_larger_batchnorm_dropout",
        conv_channels=[32, 64],
        dense_units=[256],
        use_batchnorm=True,
        conv_dropout=0.10,
        dense_dropout=0.30,
    ),
]

# ---------------------------------------------------------------------------
# Run experiment
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_experiment(
        run_name=RUN_NAME,
        training=TRAINING,
        model_configs=MODEL_CONFIGS,
    )