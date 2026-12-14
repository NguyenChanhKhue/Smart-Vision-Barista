import sys
from pathlib import Path

import torch

from PIL import Image
from ultralytics import YOLO
from ultralytics.data.augment import classify_transforms


AI_DIR = Path(__file__).resolve().parents[2]
ROOT = AI_DIR.parent

sys.path.insert(0, str(AI_DIR))

from models.conv import CustomConv


WEIGHTS = (
    ROOT
    / "runs/classify/runs/vision"
    / "drinks_smoke/weights/best.pt"
)

IMAGE_PATH = AI_DIR / "samples/drink.png"


def load_conv_models():

    # 1. Nạp YOLO gốc
    yolo = YOLO(str(WEIGHTS))

    reference = yolo.model.float().cpu().eval()

    # 2. Lấy Layer 0
    original_conv = reference.model[0]

    if not hasattr(original_conv, "bn"):
        raise ValueError(
            "Can checkpoint chua fuse BatchNorm."
        )

    # 3. Tạo Conv tự code
    custom_conv = CustomConv(
        in_channels=3,
        out_channels=16,
        kernel_size=3,
        stride=2
    )

    # 4. Sao chép cấu hình BatchNorm
    custom_conv.bn.eps = original_conv.bn.eps

    custom_conv.bn.momentum = (
        original_conv.bn.momentum
    )

    # 5. Sao chép toàn bộ trọng số
    custom_conv.load_state_dict(
        original_conv.state_dict(),
        strict=True
    )

    custom_conv.eval()

    return original_conv, custom_conv


def load_image():

    # Đọc ảnh
    image = Image.open(IMAGE_PATH).convert("RGB")

    # Tiền xử lý ảnh
    transform = classify_transforms(224)

    image_tensor = transform(image)

    # Thêm chiều batch
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor


def main():

    original_conv, custom_conv = load_conv_models()

    image_tensor = load_image()

    print("===== INPUT =====")

    print("Image shape:", image_tensor.shape)

    print("\\n===== ORIGINAL CONV =====")

    print(original_conv)

    print("\\n===== CUSTOM CONV =====")

    print(custom_conv)

    # Chạy cả hai mô hình
    with torch.inference_mode():

        original_output = original_conv(image_tensor)

        custom_output = custom_conv(image_tensor)

    # Tính sai lệch
    difference = (
        original_output - custom_output
    ).abs()

    max_error = difference.max().item()

    mean_error = difference.mean().item()

    print("\\n===== COMPARISON =====")

    print("Original shape:", original_output.shape)

    print("Custom shape:", custom_output.shape)

    print("Max error:", max_error)

    print("Mean error:", mean_error)

    # Kiểm chứng kết quả
    torch.testing.assert_close(
        original_output,
        custom_output,
        rtol=1e-5,
        atol=1e-6
    )

    print("\\nPARITY TEST PASSED")


if __name__ == "__main__":
    main()
