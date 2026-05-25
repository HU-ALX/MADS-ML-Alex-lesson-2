from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import torch

from src.helpers.device import DeviceInfo


def timestamp() -> str:
    """
    Creates a readable timestamp for run names and result files.
    """

    return datetime.now().strftime("%Y%m%d_%H%M%S")


def sanitize_name(name: str) -> str:
    """
    Makes a user-provided run name safe for filenames and MLflow run names.
    """

    name = name.strip().lower()
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def build_run_label(user_run_name: str | None) -> str:
    """
    Builds a readable run label.

    If the user provides a name:
        my_experiment_20260510_221500

    If not:
        unnamed_run_20260510_221500
    """

    if user_run_name and user_run_name.strip():
        base_name = sanitize_name(user_run_name)
    else:
        base_name = "unnamed_run"

    return f"{base_name}_{timestamp()}"


def setup_mlflow(
    experiment_name: str,
    tracking_dir: str = "mlruns",
) -> None:
    """
    Sets up local MLflow tracking.

    MLflow internally stores runs using generated IDs inside mlruns/.
    Those folder names are normal. The readable run name is visible in the
    MLflow dashboard and is also logged as a tag.
    """

    tracking_path = Path(tracking_dir)
    tracking_path.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_path.resolve().as_uri())
    mlflow.set_experiment(experiment_name)


def log_run_identity_to_mlflow(
    *,
    run_label: str,
    user_run_name: str | None,
    config_name: str,
) -> None:
    """
    Logs readable naming metadata for filtering in MLflow.
    """

    mlflow.set_tag("run_label", run_label)
    mlflow.set_tag("user_run_name", user_run_name or "unnamed run")
    mlflow.set_tag("architecture_name", config_name)

    mlflow.log_param("run_label", run_label)
    mlflow.log_param("user_run_name", user_run_name or "unnamed run")


def log_device_to_mlflow(device_info: DeviceInfo) -> None:
    """
    Logs whether CPU, CUDA GPU, or Apple MPS GPU was used.
    """

    mlflow.log_param("device", str(device_info.device))
    mlflow.log_param("device_backend", device_info.backend)
    mlflow.log_param("device_name", device_info.name)
    mlflow.log_param("is_gpu", device_info.is_gpu)

    if device_info.backend == "cuda":
        mlflow.log_param("cuda_available", torch.cuda.is_available())
        mlflow.log_param("cuda_device_count", torch.cuda.device_count())
        mlflow.log_param("cuda_version", torch.version.cuda)


def log_config_to_mlflow(config: Any) -> None:
    """
    Logs all fields from a dataclass-like config object.
    """

    for key, value in vars(config).items():
        mlflow.log_param(key, str(value))


def log_training_settings_to_mlflow(
    *,
    batchsize: int,
    epochs: int,
    learning_rate: float,
    train_steps: int,
    valid_steps: int,
    parameter_count: int,
) -> None:
    """
    Logs common training settings.
    """

    mlflow.log_param("batchsize", batchsize)
    mlflow.log_param("epochs", epochs)
    mlflow.log_param("learning_rate", learning_rate)
    mlflow.log_param("train_steps", train_steps)
    mlflow.log_param("valid_steps", valid_steps)
    mlflow.log_param("parameter_count", parameter_count)


def set_regularization_tags(config: Any) -> None:
    """
    Adds useful MLflow tags so runs can be filtered in the dashboard.
    """

    mlflow.set_tag("model_family", "cnn")

    has_batchnorm = bool(config.use_batchnorm)
    has_dropout = bool(config.conv_dropout > 0 or config.dense_dropout > 0)

    if has_batchnorm and has_dropout:
        regularization = "batchnorm_and_dropout"
    elif has_batchnorm:
        regularization = "batchnorm"
    elif has_dropout:
        regularization = "dropout"
    else:
        regularization = "none"

    mlflow.set_tag("regularization", regularization)


def log_epoch_metrics_to_mlflow(
    *,
    epoch: int,
    train_loss: float,
    valid_loss: float,
    valid_accuracy: float,
) -> None:
    """
    Logs metrics for one epoch.
    """

    mlflow.log_metric("train_loss", train_loss, step=epoch)
    mlflow.log_metric("valid_loss", valid_loss, step=epoch)
    mlflow.log_metric("valid_accuracy", valid_accuracy, step=epoch)


def log_final_metrics_to_mlflow(
    *,
    final_train_loss: float,
    final_valid_loss: float,
    final_valid_accuracy: float,
    run_seconds: float,
) -> None:
    """
    Logs final metrics separately so they are easy to sort/filter in MLflow.
    """

    mlflow.log_metric("final_train_loss", final_train_loss)
    mlflow.log_metric("final_valid_loss", final_valid_loss)
    mlflow.log_metric("final_valid_accuracy", final_valid_accuracy)
    mlflow.log_metric("run_seconds", run_seconds)