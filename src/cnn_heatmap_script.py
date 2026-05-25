from __future__ import annotations

import ast
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


WIDTH_ORDER = ["large", "xlarge", "xxlarge"]
DEPTH_ORDER = [4, 6, 8, 10]


def parse_width_name(row: pd.Series) -> str:
    """
    Reads the width level from the model name.

    Example:
        width_xlarge_depth_8_dense512 -> xlarge

    Fallback:
        infer width from the maximum convolution channel count.
    """

    name = str(row.get("name", ""))

    match = re.search(r"width_([a-zA-Z]+)_depth", name)
    if match:
        return match.group(1)

    conv_channels = ast.literal_eval(row["conv_channels"])
    max_channel = max(conv_channels)

    if max_channel <= 128:
        return "large"

    if max_channel <= 256:
        return "xlarge"

    return "xxlarge"


def parse_depth(row: pd.Series) -> int:
    """
    Reads convolutional depth from the model name.

    Example:
        width_xlarge_depth_8_dense512 -> 8

    Fallback:
        count the number of convolution channels.
    """

    name = str(row.get("name", ""))

    match = re.search(r"depth_(\d+)", name)
    if match:
        return int(match.group(1))

    conv_channels = ast.literal_eval(row["conv_channels"])
    return len(conv_channels)


def parse_pooling_count(row: pd.Series) -> int:
    """
    Counts pooling layers.

    This is printed for reference only. It is not used as a heatmap axis
    in this experiment because pooling is controlled, not tested directly.
    """

    if "pool_layers" not in row or pd.isna(row["pool_layers"]):
        return -1

    pool_layers = ast.literal_eval(row["pool_layers"])
    return int(sum(pool_layers))


def main() -> None:
    input_path = Path("reports") / "cnn_layer_results_latest.csv"
    output_path = Path("plots") / "extreme_cnn_width_depth_heatmap.png"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    required_columns = {"name", "conv_channels", "final_valid_accuracy"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns in {input_path}: {missing_columns}"
        )

    df["width_name"] = df.apply(parse_width_name, axis=1)
    df["depth"] = df.apply(parse_depth, axis=1)
    df["pooling_count"] = df.apply(parse_pooling_count, axis=1)
    df["validation_accuracy_percent"] = df["final_valid_accuracy"] * 100

    heatmap_data = df.pivot_table(
        index="width_name",
        columns="depth",
        values="validation_accuracy_percent",
        aggfunc="mean",
    )

    heatmap_data = heatmap_data.reindex(index=WIDTH_ORDER)
    heatmap_data = heatmap_data.reindex(columns=DEPTH_ORDER)

    fig, ax = plt.subplots(figsize=(9, 6))

    image = ax.imshow(
        heatmap_data,
        cmap="RdYlGn_r",
        aspect="auto",
    )

    ax.set_title("Validation Accuracy by CNN Width and Depth")
    ax.set_xlabel("Convolutional depth")
    ax.set_ylabel("Convolutional width")

    ax.set_xticks(range(len(heatmap_data.columns)))
    ax.set_xticklabels(heatmap_data.columns)

    ax.set_yticks(range(len(heatmap_data.index)))
    ax.set_yticklabels(heatmap_data.index)

    for row_index, width_name in enumerate(heatmap_data.index):
        for col_index, depth in enumerate(heatmap_data.columns):
            value = heatmap_data.loc[width_name, depth]

            if pd.isna(value):
                text = "N/A"
            else:
                text = f"{value:.2f}%"

            ax.text(
                col_index,
                row_index,
                text,
                ha="center",
                va="center",
                color="black",
            )

    fig.colorbar(image, ax=ax, label="Validation accuracy (%)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()

    print(f"Saved heatmap to: {output_path}")

    best_row = df.sort_values("final_valid_accuracy", ascending=False).iloc[0]

    print("\nBest model:")
    print(f"name: {best_row['name']}")
    print(f"width: {best_row['width_name']}")
    print(f"depth: {best_row['depth']}")
    print(f"pooling_count: {best_row['pooling_count']}")
    print(f"validation_accuracy: {best_row['final_valid_accuracy']:.4f}")

    print("\nTop 5 models:")
    top_5 = df.sort_values("final_valid_accuracy", ascending=False).head(5)
    print(
        top_5[
            [
                "name",
                "width_name",
                "depth",
                "pooling_count",
                "parameter_count",
                "final_valid_accuracy",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()