import sys
from pathlib import Path

import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ultralytics import YOLO


AI_DIR = Path(__file__).resolve().parents[2]

ROOT = AI_DIR.parent

sys.path.insert(0, str(AI_DIR))

from models.bottleneck import CustomBottleneck

from compare_conv import WEIGHTS, load_image


OUTPUT_DIR = ROOT / "runs/yolo_lab/bottleneck"


def save_feature_maps(features, filename, title):

    features = features[0].cpu().numpy()

    channels = features.shape[0]

    columns = 4

    rows = (channels + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(14, rows * 3.5),
        squeeze=False
    )

    fig.suptitle(title, fontsize=18)

    for index, ax in enumerate(axes.flat):

        if index < channels:

            ax.imshow(
                features[index],
                cmap="viridis"
            )

            ax.set_title(
                f"Channel {index + 1}"
            )

        ax.axis("off")

    plt.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=150
    )

    plt.close(fig)


def compare_shortcut_images(x, fx, y):

    fig, axes = plt.subplots(
        4, 3,
        figsize=(13, 15)
    )

    selected_channels = [0, 3, 7, 15]

    for row, channel in enumerate(selected_channels):

        tensors = [
            x[0, channel],
            fx[0, channel],
            y[0, channel]
        ]

        # Dùng chung thang màu trong một hàng
        vmin = min(
            tensor.min().item()
            for tensor in tensors
        )

        vmax = max(
            tensor.max().item()
            for tensor in tensors
        )

        titles = [
            "Input X",
            "Without Shortcut F(X)",
            "With Shortcut X + F(X)"
        ]

        for col, tensor in enumerate(tensors):

            axes[row, col].imshow(
                tensor.cpu().numpy(),
                cmap="viridis",
                vmin=vmin,
                vmax=vmax
            )

            axes[row, col].set_title(
                f"Channel {channel + 1} - {titles[col]}"
            )

            axes[row, col].axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "05_compare_shortcut.png",
        dpi=150
    )

    plt.close(fig)


def print_statistics(name, tensor):

    print(f"\n===== {name} =====")

    print("Shape:", tensor.shape)

    print("Min:", tensor.min().item())

    print("Max:", tensor.max().item())

    print("Mean:", tensor.mean().item())

    print(
        "Std:",
        tensor.std(unbiased=False).item()
    )

    print(
        "MeanAbs:",
        tensor.abs().mean().item()
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Nạp mô hình gốc
    reference = (
        YOLO(str(WEIGHTS))
        .model.float()
        .cpu()
        .eval()
    )

    # 2. Lấy Bottleneck trong Layer 2
    original = reference.model[2].m[0]

    # 3. Tạo Bottleneck tự code
    custom = CustomBottleneck(
        in_channels=16,
        out_channels=16,
        shortcut=True,
        kernel_size=(3, 3),
        expansion=0.5
    )

    # 4. Sao chép trọng số
    custom.load_state_dict(
        original.state_dict(),
        strict=True
    )

    # Sao chép cấu hình BatchNorm
    for source, target in [
        (original.cv1, custom.cv1),
        (original.cv2, custom.cv2)
    ]:

        target.bn.eps = source.bn.eps

        target.bn.momentum = source.bn.momentum

    custom.eval()

    # 5. Lấy Tensor đầu vào thực tế
    captured = {}

    def capture_input(module, inputs):

        captured["x"] = inputs[0].detach().clone()

    hook = original.register_forward_pre_hook(
        capture_input
    )

    image = load_image()

    try:

        with torch.inference_mode():

            reference(image)

    finally:

        hook.remove()

    x = captured["x"]

    # 6. Tính toán từng bước
    with torch.inference_mode():

        cv1_output = custom.cv1(x)

        without_shortcut = custom.cv2(cv1_output)

        with_shortcut = custom(x)

        original_output = original(x)

    # 7. Kiểm chứng với YOLO gốc
    torch.testing.assert_close(
        with_shortcut,
        original_output,
        rtol=1e-5,
        atol=1e-6
    )

    # 8. Kiểm chứng công thức Shortcut
    torch.testing.assert_close(
        with_shortcut,
        x + without_shortcut
    )

    print("BOTTLENECK VERIFIED")

    # 9. In số liệu thống kê
    print_statistics("INPUT", x)

    print_statistics("AFTER CONV 1", cv1_output)

    print_statistics(
        "WITHOUT SHORTCUT",
        without_shortcut
    )

    print_statistics(
        "WITH SHORTCUT",
        with_shortcut
    )

    # 10. Đo sự thay đổi
    difference = (
        with_shortcut - without_shortcut
    ).abs()

    print("\n===== SHORTCUT EFFECT =====")

    print(
        "Mean absolute difference:",
        difference.mean().item()
    )

    print(
        "Max absolute difference:",
        difference.max().item()
    )

    # 11. Lưu hình ảnh
    save_feature_maps(
        x,
        "01_input.png",
        "Bottleneck Input"
    )

    save_feature_maps(
        cv1_output,
        "02_conv1.png",
        "After Conv 1"
    )

    save_feature_maps(
        without_shortcut,
        "03_without_shortcut.png",
        "Without Shortcut"
    )

    save_feature_maps(
        with_shortcut,
        "04_with_shortcut.png",
        "With Shortcut"
    )

    compare_shortcut_images(
        x,
        without_shortcut,
        with_shortcut
    )

    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()