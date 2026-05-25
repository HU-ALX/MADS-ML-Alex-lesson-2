# Fashion-MNIST CNN Architecture Experiment

## Overview

This project runs a controlled machine learning experiment on the Fashion-MNIST dataset.

The goal is to understand how the number of convolutional and pooling blocks interacts with the size of the dense classification layer.

The experiment compares multiple CNN architectures while keeping the training setup fixed. Results are logged to MLflow and exported to CSV for reporting and visualization.

---

## Business / Research Question

How does the number of convolution + pooling blocks affect validation accuracy, and how does this interact with the size of the dense layer?

---

## Experiment Design

The experiment tests the following architecture grid:

| Convolution + Pooling Blocks | Dense Layer Sizes |
|---:|---:|
| 1 block | 64, 128, 256 |
| 2 blocks | 64, 128, 256 |
| 3 blocks | 64, 128, 256 |

This results in 9 model configurations.

All other training settings are kept fixed:

```text
Dataset: Fashion-MNIST
Batch size: 64
Epochs: 3
Optimizer: Adam
Learning rate: 0.001
Loss function: CrossEntropyLoss
```

---

## Project Structure

```text
src/
├── helpers/
│   ├── device.py
│   ├── experiment_runner.py
│   ├── logger.py
│   └── mlflow_utils.py
│
├── layers/
│   └── blocks.py
│
├── models/
│   └── cnn_classifier.py
│
├── run_cnn_experiment.py
└── make_cnn_layer_heatmap.py

reports/
plots/
mlruns/
```

---

## Main Entry Point

The main file is:

```text
src/run_cnn_experiment.py
```

This file is intentionally kept small. It only contains:

```text
RUN_NAME
TRAINING
MODEL_CONFIGS
```

The actual training, evaluation, logging, device selection, and result saving are handled by helper functions.

---

## Setup

Install dependencies:

```bash
uv sync
```

If the virtual environment is already active, regular `python` commands can also be used.

---

## Run the Experiment

### Windows PowerShell

```powershell
python -m src.run_cnn_experiment
```

### Linux / macOS

```bash
python -m src.run_cnn_experiment
```

---

## Quick Test Run

For a quick test, edit `src/run_cnn_experiment.py` and set:

```python
train_steps=100
valid_steps=100
```

Then run:

```bash
python -m src.run_cnn_experiment
```

For the full experiment, set:

```python
train_steps=None
valid_steps=None
```

---

## View Results in MLflow

Start the MLflow dashboard.

### Windows PowerShell

```powershell
mlflow server --backend-store-uri .\mlruns --host 127.0.0.1 --port 5000 --workers 1
```

### Linux / macOS

```bash
mlflow server --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000 --workers 1
```

Open:

```text
http://127.0.0.1:5000
```

MLflow stores experiments internally using generated IDs. This is expected. Human-readable run names are available in the MLflow dashboard through the run name, tags, and parameters.

---

## Generate the Heatmap

After running the experiment, create the report visualization:

```bash
python -m src.make_cnn_layer_heatmap
```

The heatmap is saved to:

```text
plots/cnn_conv_depth_dense_size_heatmap.png
```

This image shows:

```text
x-axis: dense layer size
y-axis: number of convolution + pooling blocks
color: validation accuracy
```

---

## Outputs

The experiment creates the following outputs:

```text
reports/<run_name>_<timestamp>_cnn_layer_results.csv
reports/cnn_layer_results_latest.csv
plots/cnn_conv_depth_dense_size_heatmap.png
mlruns/
```

### Output Meaning

| Output | Description |
|---|---|
| `reports/...cnn_layer_results.csv` | Timestamped experiment result file |
| `reports/cnn_layer_results_latest.csv` | Most recent result file |
| `plots/cnn_conv_depth_dense_size_heatmap.png` | Heatmap for the report |
| `mlruns/` | MLflow tracking data |

---

# Key Files and Functions

## `src/run_cnn_experiment.py`

Client-facing configuration file.

Contains:

```text
RUN_NAME
TRAINING
MODEL_CONFIGS
```

Use this file to change:

```text
run name
batch size
epochs
learning rate
train/validation steps
model architectures
```

---

## `src/helpers/experiment_runner.py`

Contains the core experiment workflow.

### `run_experiment()`

Runs the complete experiment.

Responsibilities:

```text
set up logging
set up MLflow
select compute device
load Fashion-MNIST
run every model configuration
save results to CSV
print the best model
```

### `run_single_model()`

Runs one model configuration.

Responsibilities:

```text
create model
train model
evaluate model
log metrics to MLflow
return final result
```

### `train_one_epoch()`

Trains the model for one epoch.

Responsibilities:

```text
forward pass
loss calculation
backpropagation
optimizer update
average train loss calculation
```

### `evaluate()`

Evaluates the model on validation data.

Returns:

```text
validation loss
validation accuracy
```

### `load_fashion_mnist_streamers()`

Loads Fashion-MNIST using the MADS dataset tooling.

### `save_results()`

Saves experiment results to:

```text
timestamped CSV
latest CSV
```

---

## `src/helpers/device.py`

Handles CPU/GPU selection and experiment timing.

### `get_compute_device()`

Selects the best available device:

```text
CUDA GPU → Apple MPS GPU → CPU
```

### `describe_device()`

Creates a readable description of the selected device.

Example:

```text
Using GPU: backend=cuda, name=NVIDIA GeForce RTX 5090, torch_device=cuda
```

### `ExperimentTimer`

Measures how long each model run takes.

---

## `src/helpers/logger.py`

Handles console logging.

### `setup_logger()`

Creates a reusable logger so that output is readable and consistent.

---

## `src/helpers/mlflow_utils.py`

Handles MLflow setup and MLflow logging.

### `build_run_label()`

Creates a readable run label.

Example:

```text
conv_pool_depth_dense_size_20260525_180539
```

If no run name is provided, the label becomes:

```text
unnamed_run_YYYYMMDD_HHMMSS
```

### `setup_mlflow()`

Initializes local MLflow tracking.

### `log_run_identity_to_mlflow()`

Logs readable run metadata, including:

```text
run label
user run name
architecture name
```

### `log_device_to_mlflow()`

Logs whether CPU, CUDA, or MPS was used.

### `log_config_to_mlflow()`

Logs architecture settings such as:

```text
conv_channels
dense_units
use_batchnorm
conv_dropout
dense_dropout
```

### `log_training_settings_to_mlflow()`

Logs training settings such as:

```text
batch size
epochs
learning rate
train steps
validation steps
parameter count
```

### `log_epoch_metrics_to_mlflow()`

Logs per-epoch metrics:

```text
train loss
validation loss
validation accuracy
```

### `log_final_metrics_to_mlflow()`

Logs final metrics:

```text
final train loss
final validation loss
final validation accuracy
run time
```

---

## `src/layers/blocks.py`

Contains reusable neural network blocks.

### `ConvBlock`

A reusable convolutional block.

Structure:

```text
Conv2d → optional BatchNorm2d → ReLU → optional MaxPool2d → optional Dropout2d
```

Used to extract spatial image features.

### `DenseBlock`

A reusable dense layer block.

Structure:

```text
Linear → optional BatchNorm1d → ReLU → optional Dropout
```

Used for classification after convolutional feature extraction.

---

## `src/models/cnn_classifier.py`

Contains the CNN model.

### `CNNClassifier`

Builds a CNN from the configuration passed in `MODEL_CONFIGS`.

Example:

```python
conv_channels=[16, 32]
dense_units=[128]
```

This creates:

```text
2 convolution + pooling blocks
1 dense classification layer with 128 units
```

The model uses `ModuleList`, allowing the number of layers to be treated as a hyperparameter.

### `_calculate_flatten_size()`

Automatically calculates the number of features after the convolutional layers.

This prevents manual shape calculations when changing the number of convolution or pooling blocks.

---

## `src/make_cnn_layer_heatmap.py`

Creates the main report visualization.

Reads:

```text
reports/cnn_layer_results_latest.csv
```

Creates:

```text
plots/cnn_conv_depth_dense_size_heatmap.png
```
