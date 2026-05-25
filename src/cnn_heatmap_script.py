from __future__ import annotations

import ast
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_conv_depth(value: str) -> int:
    """
    Converts a conv_channels value such as '[16, 32, 64]' into depth 3.
    """

    channels = ast.literal_eval(value)
    return len(channels)


def parse_dense_size(value: str) -> int:
    """
    Converts a dense_units value such as '[128]' into 128.
    """

    dense_units = ast.literal_eval(value)
    return int(dense_units[0])


def main() -> None:
    input_path = Path("reports") / "cnn_layer_results_latest.csv"
    output_path = Path("plots") / "cnn_conv_depth_dense_size_heatmap.png"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    df["conv_depth"] = df["conv_channels"].apply(parse_conv_depth)
    df["dense_size"] = df["dense_units"].apply(parse_dense_size)
    df["validation_accuracy_percent"] = df["final_valid_accuracy"] * 100

    heatmap_data = df.pivot(
        index="conv_depth",
        columns="dense_size",
        values="validation_accuracy_percent",
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(heatmap_data, cmap="RdYlGn_r")

    ax.set_title("Validation Accuracy by CNN Depth and Dense Layer Size")
    ax.set_xlabel("Dense layer size")
    ax.set_ylabel("Number of convolution + pooling blocks")

    ax.set_xticks(range(len(heatmap_data.columns)))
    ax.set_xticklabels(heatmap_data.columns)

    ax.set_yticks(range(len(heatmap_data.index)))
    ax.set_yticklabels(heatmap_data.index)

    for row_index, conv_depth in enumerate(heatmap_data.index):
        for col_index, dense_size in enumerate(heatmap_data.columns):
            value = heatmap_data.loc[conv_depth, dense_size]
            ax.text(
                col_index,
                row_index,
                f"{value:.2f}%",
                ha="center",
                va="center",
                color="black",
            )

    fig.colorbar(image, ax=ax, label="Validation accuracy (%)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()

    print(f"Saved heatmap to: {output_path}")


if __name__ == "__main__":
    main()