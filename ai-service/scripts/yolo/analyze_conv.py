import csv
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from compare_conv import (
    load_conv_models,
    load_image,
    ROOT
)


OUTPUT_DIR = ROOT / "runs/yolo_lab/conv"


def analyze_features(features):

    results = []

    # Loại bỏ chiều batch
    features = features[0]

    print("\n========== FEATURE MAP ANALYSIS ==========\n")

    print(
        f"{'Channel':<10}"
        f"{'Min':>12}"
        f"{'Max':>12}"
        f"{'Mean':>12}"
        f"{'Std':>12}"
        f"{'MeanAbs':>12}"
    )

    print("-" * 70)

    for index in range(features.shape[0]):

        channel = features[index]

        min_value = channel.min().item()

        max_value = channel.max().item()

        mean_value = channel.mean().item()

        std_value = channel.std(
            unbiased=False
        ).item()

        mean_abs = channel.abs().mean().item()

        print(
            f"{index + 1:<10}"
            f"{min_value:>12.5f}"
            f"{max_value:>12.5f}"
            f"{mean_value:>12.5f}"
            f"{std_value:>12.5f}"
            f"{mean_abs:>12.5f}"
        )

        results.append({
            "channel": index + 1,
            "min": min_value,
            "max": max_value,
            "mean": mean_value,
            "std": std_value,
            "mean_abs": mean_abs
        })

    return results


def save_csv(results):

    file_path = OUTPUT_DIR / "conv_statistics.csv"

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()

        writer.writerows(results)

    print("\nSaved CSV:", file_path)


def plot_statistics(results):

    channels = [
        row["channel"] for row in results
    ]

    means = [
        row["mean"] for row in results
    ]

    stds = [
        row["std"] for row in results
    ]

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8)
    )

    # Biểu đồ giá trị trung bình
    axes[0].bar(
        channels,
        means,
        color="steelblue"
    )

    axes[0].set_title(
        "Mean Activation per Channel"
    )

    axes[0].set_ylabel("Mean")

    axes[0].set_xticks(channels)

    axes[0].grid(
        axis="y",
        alpha=0.3
    )

    # Biểu đồ độ lệch chuẩn
    axes[1].bar(
        channels,
        stds,
        color="seagreen"
    )

    axes[1].set_title(
        "Standard Deviation per Channel"
    )

    axes[1].set_xlabel("Channel")

    axes[1].set_ylabel("Standard Deviation")

    axes[1].set_xticks(channels)

    axes[1].grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "conv_statistics.png",
        dpi=180
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    original, custom = load_conv_models()

    image = load_image()

    with torch.inference_mode():

        features = custom(image)

        original_features = original(image)

    # Kiểm tra sai lệch với YOLO gốc
    difference = (
        original_features - features
    ).abs()

    print("Tensor shape:", features.shape)

    print("Max error:", difference.max().item())

    print("Mean error:", difference.mean().item())

    torch.testing.assert_close(
        features,
        original_features,
        rtol=1e-5,
        atol=1e-6
    )

    print("PARITY TEST PASSED")

    # Phân tích từng Channel
    results = analyze_features(features)

    # Lưu kết quả
    save_csv(results)

    plot_statistics(results)

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()