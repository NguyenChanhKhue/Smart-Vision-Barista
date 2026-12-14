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


def save_feature_maps(features, filename, title):

    # Loại bỏ chiều batch
    features = features[0].cpu().numpy()

    # Tạo lưới 4 hàng 4 cột
    fig, axes = plt.subplots(
        4,
        4,
        figsize=(14, 14)
    )

    fig.suptitle(
        title,
        fontsize=20
    )

    for index, ax in enumerate(axes.flat):

        ax.imshow(
            features[index],
            cmap="viridis"
        )

        ax.set_title(
            f"Channel {index + 1}"
        )

        ax.axis("off")

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Nạp Conv đã sao chép trọng số
    original, custom = load_conv_models()

    # Đọc ảnh
    image = load_image()

    with torch.inference_mode():

        # Sau tích chập
        conv_output = custom.conv(image)

        # Sau chuẩn hóa
        bn_output = custom.bn(conv_output)

        # Sau kích hoạt
        act_output = custom.act(bn_output)

        # Kết quả YOLO gốc
        original_output = original(image)

    # Lưu ảnh từng bước
    save_feature_maps(
        conv_output,
        "01_conv.png",
        "Feature Maps after Conv2d"
    )

    save_feature_maps(
        bn_output,
        "02_batchnorm.png",
        "Feature Maps after BatchNorm"
    )

    save_feature_maps(
        act_output,
        "03_silu.png",
        "Feature Maps after SiLU"
    )

    save_feature_maps(
        original_output,
        "04_original.png",
        "Original YOLO Feature Maps"
    )

    print("Saved feature maps to:")

    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()