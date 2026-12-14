import sys
from pathlib import Path

import torch

from ultralytics import YOLO


AI_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(AI_DIR))

from models.bottleneck import CustomBottleneck

from compare_conv import WEIGHTS, load_image


def main():

    # =================================
    # 1. Nạp mô hình YOLO gốc
    # =================================

    yolo = YOLO(str(WEIGHTS))

    reference = (
        yolo.model
        .float()
        .cpu()
        .eval()
    )

    # =================================
    # 2. Lấy Layer 2
    # =================================

    layer2 = reference.model[2]

    print("\n===== LAYER 2 =====")

    print(layer2)

    # =================================
    # 3. Lấy Bottleneck bên trong
    # =================================

    original = layer2.m[0]

    print("\n===== ORIGINAL BOTTLENECK =====")

    print(original)

    if type(original).__name__ != "Bottleneck":

        raise ValueError(
            "Layer 2 does not contain "
            "the expected Bottleneck"
        )

    if not all(
        hasattr(block, "bn")
        for block in (original.cv1, original.cv2)
    ):

        raise ValueError(
            "Use an unfused checkpoint"
        )

    # =================================
    # 4. Đọc cấu hình thực tế
    # =================================

    in_channels = original.cv1.conv.in_channels

    hidden_channels = original.cv1.conv.out_channels

    out_channels = original.cv2.conv.out_channels

    kernel_1 = original.cv1.conv.kernel_size[0]

    kernel_2 = original.cv2.conv.kernel_size[0]

    expansion = hidden_channels / out_channels

    print("\n===== CONFIGURATION =====")

    print("Input channels:", in_channels)

    print("Hidden channels:", hidden_channels)

    print("Output channels:", out_channels)

    print("Kernel 1:", kernel_1)

    print("Kernel 2:", kernel_2)

    print("Expansion:", expansion)

    print("Shortcut:", original.add)

    # =================================
    # 5. Tạo Bottleneck tự code
    # =================================

    custom = CustomBottleneck(
        in_channels=in_channels,
        out_channels=out_channels,
        shortcut=original.add,
        kernel_size=(kernel_1, kernel_2),
        expansion=expansion
    )

    # =================================
    # 6. Sao chép cấu hình BatchNorm
    # =================================

    custom.cv1.bn.eps = original.cv1.bn.eps

    custom.cv1.bn.momentum = (
        original.cv1.bn.momentum
    )

    custom.cv2.bn.eps = original.cv2.bn.eps

    custom.cv2.bn.momentum = (
        original.cv2.bn.momentum
    )

    # =================================
    # 7. Sao chép trọng số
    # =================================

    custom.load_state_dict(
        original.state_dict(),
        strict=True
    )

    custom.eval()

    # =================================
    # 8. Lấy Tensor đầu vào thực tế
    # =================================

    captured = {}

    def capture_input(module, inputs):

        captured["input"] = (
            inputs[0].detach().clone()
        )

    hook = original.register_forward_pre_hook(
        capture_input
    )

    image = load_image()

    try:

        with torch.inference_mode():

            reference(image)

    finally:

        hook.remove()

    if "input" not in captured:

        raise RuntimeError(
            "Cannot capture Bottleneck input"
        )

    x = captured["input"]

    print("\n===== REAL INPUT =====")

    print("Input shape:", x.shape)

    # =================================
    # 9. Chạy hai Bottleneck
    # =================================

    with torch.inference_mode():

        original_cv1 = original.cv1(x)

        custom_cv1 = custom.cv1(x)

        original_cv2 = original.cv2(
            original_cv1
        )

        custom_cv2 = custom.cv2(
            custom_cv1
        )

        original_output = original(x)

        custom_output = custom(x)

    # =================================
    # 10. So sánh từng bước
    # =================================

    def compare_tensor(name, expected, actual):

        difference = (
            expected - actual
        ).abs()

        print(f"\n===== {name} =====")

        print("Original shape:", expected.shape)

        print("Custom shape:", actual.shape)

        print(
            "Max error:",
            difference.max().item()
        )

        print(
            "Mean error:",
            difference.mean().item()
        )

        torch.testing.assert_close(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-6
        )

        print("PASSED")

    compare_tensor(
        "CONV 1",
        original_cv1,
        custom_cv1
    )

    compare_tensor(
        "CONV 2",
        original_cv2,
        custom_cv2
    )

    compare_tensor(
        "FINAL OUTPUT",
        original_output,
        custom_output
    )

    # =================================
    # 11. So sánh số tham số
    # =================================

    original_params = sum(
        p.numel()
        for p in original.parameters()
    )

    custom_params = sum(
        p.numel()
        for p in custom.parameters()
    )

    print("\n===== PARAMETERS =====")

    print("Original:", original_params)

    print("Custom:", custom_params)

    assert original_params == custom_params

    print("\nBOTTLENECK PARITY TEST PASSED")


if __name__ == "__main__":
    main()
