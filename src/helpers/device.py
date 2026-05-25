from __future__ import annotations

import platform
import time
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DeviceInfo:
    device: torch.device
    backend: str
    name: str
    is_gpu: bool


def get_compute_device(allow_mps: bool = True) -> DeviceInfo:
    """
    Selects the best available compute device.

    Priority:
        1. NVIDIA CUDA GPU
        2. Apple Silicon MPS GPU
        3. CPU
    """

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)

        return DeviceInfo(
            device=device,
            backend="cuda",
            name=gpu_name,
            is_gpu=True,
        )

    if allow_mps and torch.backends.mps.is_available():
        return DeviceInfo(
            device=torch.device("mps"),
            backend="mps",
            name="Apple Silicon GPU / MPS",
            is_gpu=True,
        )

    cpu_name = platform.processor()

    if not cpu_name:
        cpu_name = "CPU"

    return DeviceInfo(
        device=torch.device("cpu"),
        backend="cpu",
        name=cpu_name,
        is_gpu=False,
    )


def describe_device(device_info: DeviceInfo) -> str:
    """
    Returns a readable device description for logs and MLflow.
    """

    device_type = "GPU" if device_info.is_gpu else "CPU"

    return (
        f"Using {device_type}: "
        f"backend={device_info.backend}, "
        f"name={device_info.name}, "
        f"torch_device={device_info.device}"
    )


class ExperimentTimer:
    """
    Timer for measuring experiment duration.
    """

    def __init__(self) -> None:
        self.start_time: float | None = None
        self.end_time: float | None = None

    def start(self) -> None:
        self.start_time = time.perf_counter()
        self.end_time = None

    def stop(self) -> float:
        if self.start_time is None:
            raise RuntimeError("Timer was stopped before it was started.")

        self.end_time = time.perf_counter()
        return self.elapsed_seconds

    @property
    def elapsed_seconds(self) -> float:
        if self.start_time is None:
            return 0.0

        end = self.end_time if self.end_time is not None else time.perf_counter()
        return end - self.start_time