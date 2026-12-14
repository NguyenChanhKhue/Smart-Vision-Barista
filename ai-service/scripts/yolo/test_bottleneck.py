import sys
from pathlib import Path

import torch


AI_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(AI_DIR))

from models.bottleneck import CustomBottleneck


def main():

    torch.manual_seed(42)

    # =================================
    # TEST 1: Khởi tạo Bottleneck
    # =================================

    model = CustomBottleneck(
        in_channels=16,
        out_channels=16,
        shortcut=True,
        kernel_size=(3, 3),
        expansion=0.5
    )

    model.eval()

    print("\n===== MODEL =====")

    print(model)

    # =================================
    # TEST 2: Tạo Tensor đầu vào
    # =================================

    x = torch.randn(1, 16, 56, 56)

    print("\n===== INPUT =====")

    print("Input shape:", x.shape)

    # =================================
    # TEST 3: Kiểm tra Forward
    # =================================

    with torch.no_grad():

        cv1_output = model.cv1(x)

        cv2_output = model.cv2(cv1_output)

        final_output = model(x)

    print("\n===== OUTPUT =====")

    print("After Conv 1:", cv1_output.shape)

    print("After Conv 2:", cv2_output.shape)

    print("Final output:", final_output.shape)

    print("Shortcut enabled:", model.add)

    assert cv1_output.shape == (1, 8, 56, 56)

    assert cv2_output.shape == (1, 16, 56, 56)

    assert final_output.shape == x.shape

    # =================================
    # TEST 4: Kiểm tra phép cộng
    # =================================

    expected = x + cv2_output

    torch.testing.assert_close(
        final_output,
        expected
    )

    print("\nShortcut test: PASSED")

    # =================================
    # TEST 5: Đếm tham số
    # =================================

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\n===== PARAMETERS =====")

    print("Total parameters:", total_params)

    assert total_params == 2352

    # =================================
    # TEST 6: Tắt Shortcut
    # =================================

    no_shortcut = CustomBottleneck(
        in_channels=16,
        out_channels=16,
        shortcut=False,
        expansion=0.5
    )

    no_shortcut.load_state_dict(
        model.state_dict()
    )

    no_shortcut.eval()

    with torch.no_grad():

        output_without_shortcut = no_shortcut(x)

    torch.testing.assert_close(
        output_without_shortcut,
        cv2_output
    )

    print("No shortcut test: PASSED")

    # =================================
    # TEST 7: Khác số kênh
    # =================================

    different_channels = CustomBottleneck(
        in_channels=16,
        out_channels=32,
        shortcut=True
    )

    different_channels.eval()

    with torch.no_grad():

        different_output = different_channels(x)

    assert different_channels.add is False

    assert different_output.shape == (
        1, 32, 56, 56
    )

    print("Different channels test: PASSED")

    # =================================
    # TEST 8: Kiểm tra Gradient
    # =================================

    model.train()

    x_train = torch.randn(
        2, 16, 56, 56,
        requires_grad=True
    )

    output = model(x_train)

    loss = output.square().mean()

    loss.backward()

    assert x_train.grad is not None

    assert torch.isfinite(x_train.grad).all()

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

    print("\n===== GRADIENT =====")

    print("Loss:", loss.item())

    print(
        "Input gradient mean:",
        x_train.grad.abs().mean().item()
    )

    print("Gradient test: PASSED")

    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
