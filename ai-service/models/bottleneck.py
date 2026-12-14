import torch
import torch.nn as nn

from .conv import CustomConv


class CustomBottleneck(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        shortcut=True,
        kernel_size=(3, 3),
        expansion=0.5
    ):

        super().__init__()

        # 1. Tính số kênh ẩn
        hidden_channels = int(
            out_channels * expansion
        )

        if hidden_channels < 1:
            raise ValueError(
                "Hidden channels must be positive"
            )

        # 2. Conv Block thứ nhất
        self.cv1 = CustomConv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=kernel_size[0],
            stride=1
        )

        # 3. Conv Block thứ hai
        self.cv2 = CustomConv(
            in_channels=hidden_channels,
            out_channels=out_channels,
            kernel_size=kernel_size[1],
            stride=1
        )

        # 4. Kiểm tra điều kiện Shortcut
        self.add = (
            shortcut
            and in_channels == out_channels
        )

    def forward(self, x):

        # Lưu dữ liệu đầu vào
        identity = x

        # Đi qua Conv Block thứ nhất
        out = self.cv1(x)

        # Đi qua Conv Block thứ hai
        out = self.cv2(out)

        # Thực hiện Residual Connection
        if self.add:
            out = identity + out

        return out
