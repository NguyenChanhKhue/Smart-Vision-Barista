import sys
from pathlib import Path

import torch


# Thêm thư mục ai-service vào đường dẫn import
AI_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AI_DIR))

from models.conv import CustomConv


def main():

    # Cố định số ngẫu nhiên
    torch.manual_seed(42)

    # Tạo Layer 0
    model = CustomConv(
        in_channels=3,
        out_channels=16,
        kernel_size=3,
        stride=2
    )

    model.eval()

    # Tạo ảnh giả
    image = torch.randn(1, 3, 224, 224)

    print("===== MODEL =====")
    print(model)

    print("\\n===== INPUT =====")
    print(image.shape)

    # Chạy từng thành phần
    with torch.no_grad():

        conv_output = model.conv(image)

        bn_output = model.bn(conv_output)

        silu_output = model.act(bn_output)

        final_output = model(image)

    print("\\n===== OUTPUT =====")

    print("Sau Conv2d:", conv_output.shape)

    print("Sau BatchNorm:", bn_output.shape)

    print("Sau SiLU:", silu_output.shape)

    print("Final output:", final_output.shape)

    # Đếm tham số
    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("\\n===== PARAMETERS =====")

    print("Total parameters:", total_params)

    # Kiểm tra tự động
    assert final_output.shape == (1, 16, 112, 112)

    assert total_params == 464

    torch.testing.assert_close(
        final_output,
        silu_output
    )

    print("\\nTEST PASSED")


if __name__ == "__main__":
    main()
