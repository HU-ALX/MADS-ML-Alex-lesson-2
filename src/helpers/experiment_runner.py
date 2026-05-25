from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch import nn

from mads_datasets import DatasetFactoryProvider, DatasetType
from mltrainer.preprocessors import BasePreprocessor

from src.helpers.device import ExperimentTimer, describe_device, get_compute_device
from src.helpers.logger import setup_logger
from src.helpers.mlflow_utils import (
    build_run_label,
    log_config_to_mlflow,
    log_device_to_mlflow,
    log_epoch_metrics_to_mlflow,
    log_final_metrics_to_mlflow,
    log_run_identity_to_mlflow,
    log_training_settings_to_mlflow,
    set_regularization_tags,
    setup_mlflow,
)
from src.models.cnn_classifier import CNNClassifier


@dataclass
class ModelConfig:
    """
    Configuration for one CNN architecture.
    """

    name: str
    conv_channels: list[int]
    dense_units: list[int]
    pool_layers: list[bool]
    use_batchnorm: bool
    conv_dropout: float
    dense_dropout: float


@dataclass
class TrainingConfig:
    """
    General training hyperparameters.
    """

    batchsize: int = 64
    epochs: int = 3
    learning_rate: float = 1e-3
    train_steps: int | None = None
    valid_steps: int | None = None
    seed: int = 42

    experiment_name: str = "fashion_mnist_cnn_layer_experiments"
    tracking_dir: str = "mlruns"
    reports_dir: str = "reports"
    plots_dir: str = "plots"


@dataclass
class ExperimentResult:
    """
    Final result of one completed model run.
    """

    run_label: str
    name: str
    conv_channels: str
    dense_units: str
    use_batchnorm: bool
    conv_dropout: float
    dense_dropout: float
    batchsize: int
    epochs: int
    learning_rate: float
    train_steps: int
    valid_steps: int
    parameter_count: int
    final_train_loss: float
    final_valid_loss: float
    final_valid_accuracy: float
    device: str
    device_backend: str
    device_name: str
    is_gpu: bool
    run_seconds: float
    pool_layers: str


def set_seed(seed: int) -> None:
    """
    Set random seeds for more reproducible results.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    """
    Count trainable parameters in the model.
    """

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def train_one_epoch(
    model: nn.Module,
    dataloader,
    loss_fn: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    train_steps: int,
) -> float:
    """
    Train the model for one epoch and return average training loss.
    """

    model.train()

    total_loss = 0.0
    total_batches = 0

    for step, batch in enumerate(dataloader):
        if step >= train_steps:
            break

        x, y = batch
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        logits = model(x)
        loss = loss_fn(logits, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_batches += 1

    if total_batches == 0:
        raise RuntimeError("No training batches were processed.")

    return total_loss / total_batches


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader,
    loss_fn: nn.Module,
    device: torch.device,
    valid_steps: int,
) -> tuple[float, float]:
    """
    Evaluate the model and return validation loss and validation accuracy.
    """

    model.eval()

    total_loss = 0.0
    total_batches = 0
    correct = 0
    total = 0

    for step, batch in enumerate(dataloader):
        if step >= valid_steps:
            break

        x, y = batch
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = loss_fn(logits, y)
        predictions = logits.argmax(dim=1)

        correct += (predictions == y).sum().item()
        total += y.size(0)

        total_loss += loss.item()
        total_batches += 1

    if total_batches == 0:
        raise RuntimeError("No validation batches were processed.")

    valid_loss = total_loss / total_batches
    valid_accuracy = correct / total

    return valid_loss, valid_accuracy


def load_fashion_mnist_streamers(batchsize: int):
    """
    Load Fashion-MNIST through mads_datasets.
    """

    fashionfactory = DatasetFactoryProvider.create_factory(DatasetType.FASHION)
    preprocessor = BasePreprocessor()

    streamers = fashionfactory.create_datastreamer(
        batchsize=batchsize,
        preprocessor=preprocessor,
    )

    return streamers["train"], streamers["valid"]


def run_single_model(
    *,
    run_label: str,
    user_run_name: str | None,
    config: ModelConfig,
    train,
    valid,
    training: TrainingConfig,
    train_steps: int,
    valid_steps: int,
    device_info,
    logger,
) -> ExperimentResult:
    """
    Train, evaluate, log, and return results for one model architecture.
    """

    device = device_info.device

    model = CNNClassifier(
        conv_channels=config.conv_channels,
        dense_units=config.dense_units,
        pool_layers=config.pool_layers,
        use_batchnorm=config.use_batchnorm,
        conv_dropout=config.conv_dropout,
        dense_dropout=config.dense_dropout,
    ).to(device)

    parameter_count = count_parameters(model)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=training.learning_rate)

    timer = ExperimentTimer()
    timer.start()

    final_train_loss = 0.0
    final_valid_loss = 0.0
    final_valid_accuracy = 0.0

    readable_mlflow_run_name = f"{run_label}__{config.name}"

    with mlflow.start_run(run_name=readable_mlflow_run_name):
        log_run_identity_to_mlflow(
            run_label=run_label,
            user_run_name=user_run_name,
            config_name=config.name,
        )
        set_regularization_tags(config)
        log_config_to_mlflow(config)
        log_device_to_mlflow(device_info)
        log_training_settings_to_mlflow(
            batchsize=training.batchsize,
            epochs=training.epochs,
            learning_rate=training.learning_rate,
            train_steps=train_steps,
            valid_steps=valid_steps,
            parameter_count=parameter_count,
        )

        logger.info("=" * 90)
        logger.info(f"Run label: {run_label}")
        logger.info(f"Running architecture: {config.name}")
        logger.info(f"Conv channels: {config.conv_channels}")
        logger.info(f"Dense units: {config.dense_units}")
        logger.info(f"BatchNorm: {config.use_batchnorm}")
        logger.info(f"Conv dropout: {config.conv_dropout}")
        logger.info(f"Dense dropout: {config.dense_dropout}")
        logger.info(f"Parameters: {parameter_count:,}")
        logger.info(describe_device(device_info))
        logger.info("=" * 90)
        logger.info(f"Pooling layers: {config.pool_layers}")

        for epoch in range(1, training.epochs + 1):
            final_train_loss = train_one_epoch(
                model=model,
                dataloader=train.stream(),
                loss_fn=loss_fn,
                optimizer=optimizer,
                device=device,
                train_steps=train_steps,
            )

            final_valid_loss, final_valid_accuracy = evaluate(
                model=model,
                dataloader=valid.stream(),
                loss_fn=loss_fn,
                device=device,
                valid_steps=valid_steps,
            )

            log_epoch_metrics_to_mlflow(
                epoch=epoch,
                train_loss=final_train_loss,
                valid_loss=final_valid_loss,
                valid_accuracy=final_valid_accuracy,
            )

            logger.info(
                f"Epoch {epoch:02d} | "
                f"train_loss={final_train_loss:.4f} | "
                f"valid_loss={final_valid_loss:.4f} | "
                f"valid_accuracy={final_valid_accuracy:.4f}"
            )

        run_seconds = timer.stop()

        log_final_metrics_to_mlflow(
            final_train_loss=final_train_loss,
            final_valid_loss=final_valid_loss,
            final_valid_accuracy=final_valid_accuracy,
            run_seconds=run_seconds,
        )

        logger.info(f"Finished {config.name} in {run_seconds:.2f} seconds")

    return ExperimentResult(
        run_label=run_label,
        name=config.name,
        conv_channels=str(config.conv_channels),
        dense_units=str(config.dense_units),
        use_batchnorm=config.use_batchnorm,
        conv_dropout=config.conv_dropout,
        dense_dropout=config.dense_dropout,
        batchsize=training.batchsize,
        epochs=training.epochs,
        learning_rate=training.learning_rate,
        train_steps=train_steps,
        valid_steps=valid_steps,
        parameter_count=parameter_count,
        final_train_loss=final_train_loss,
        final_valid_loss=final_valid_loss,
        final_valid_accuracy=final_valid_accuracy,
        device=str(device_info.device),
        device_backend=device_info.backend,
        device_name=device_info.name,
        is_gpu=device_info.is_gpu,
        run_seconds=run_seconds,
        pool_layers=str(config.pool_layers),
    )


def save_results(
    *,
    results: list[ExperimentResult],
    reports_dir: str,
    run_label: str,
) -> Path:
    """
    Save all results to a timestamped CSV and a latest CSV.
    """

    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([asdict(result) for result in results])

    timestamped_output = reports_path / f"{run_label}_cnn_layer_results.csv"
    latest_output = reports_path / "cnn_layer_results_latest.csv"

    df.to_csv(timestamped_output, index=False)
    df.to_csv(latest_output, index=False)

    return timestamped_output


def run_experiment(
    *,
    run_name: str | None,
    training: TrainingConfig,
    model_configs: list[ModelConfig],
) -> None:
    """
    Main experiment orchestration.

    This function intentionally lives in helpers so that run_cnn_experiment.py
    can stay small and only define hyperparameters and model architectures.
    """

    logger = setup_logger()
    set_seed(training.seed)

    Path(training.reports_dir).mkdir(parents=True, exist_ok=True)
    Path(training.plots_dir).mkdir(parents=True, exist_ok=True)
    Path(training.tracking_dir).mkdir(parents=True, exist_ok=True)

    run_label = build_run_label(run_name)

    setup_mlflow(
        experiment_name=training.experiment_name,
        tracking_dir=training.tracking_dir,
    )

    device_info = get_compute_device()

    logger.info(f"Run label: {run_label}")
    logger.info(describe_device(device_info))
    logger.info("Loading Fashion-MNIST through mads_datasets...")

    train, valid = load_fashion_mnist_streamers(batchsize=training.batchsize)

    train_steps = training.train_steps if training.train_steps is not None else len(train)
    valid_steps = training.valid_steps if training.valid_steps is not None else len(valid)

    logger.info(f"Batch size: {training.batchsize}")
    logger.info(f"Epochs: {training.epochs}")
    logger.info(f"Learning rate: {training.learning_rate}")
    logger.info(f"Train batches available: {len(train)}")
    logger.info(f"Valid batches available: {len(valid)}")
    logger.info(f"Train steps used per epoch: {train_steps}")
    logger.info(f"Valid steps used per epoch: {valid_steps}")
    logger.info(f"Number of model configurations: {len(model_configs)}")

    results: list[ExperimentResult] = []

    for config in model_configs:
        result = run_single_model(
            run_label=run_label,
            user_run_name=run_name,
            config=config,
            train=train,
            valid=valid,
            training=training,
            train_steps=train_steps,
            valid_steps=valid_steps,
            device_info=device_info,
            logger=logger,
        )
        results.append(result)

    output_path = save_results(
        results=results,
        reports_dir=training.reports_dir,
        run_label=run_label,
    )

    df = pd.DataFrame([asdict(result) for result in results])
    best = df.sort_values("final_valid_accuracy", ascending=False).iloc[0]

    logger.info("Experiment complete.")
    logger.info(f"Saved results to: {output_path}")
    logger.info(f"Also saved latest results to: {Path(training.reports_dir) / 'cnn_layer_results_latest.csv'}")
    logger.info("Best model:")
    logger.info(
        best[
            [
                "name",
                "final_valid_accuracy",
                "parameter_count",
                "device_backend",
                "device_name",
                "run_seconds",
            ]
        ].to_string()
    )

    logger.info("Open MLflow dashboard with:")
    logger.info(f"mlflow ui --backend-store-uri ./{training.tracking_dir}")