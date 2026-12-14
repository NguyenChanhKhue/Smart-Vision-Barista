import torch
import torch.nn as nn


class CustomConv(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=None
    ):

        super().__init__()

        # Tự tính padding
        if padding is None:
            padding = kernel_size // 2

        # 1. Lớp tích chập thực hiện phép tích chập
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )

        # 2. Lớp chuẩn hóa , chuẩn hóa dữ liệu đặc trưng trong mạng
        self.bn = nn.BatchNorm2d(
            num_features=out_channels,
            eps=0.001,
            momentum=0.03
        )

        # 3. Hàm kích hoạt
        self.act = nn.SiLU()

    def forward(self, x):

        # Thực hiện tích chập
        x = self.conv(x)

        # Chuẩn hóa
        x = self.bn(x)

        # Kích hoạt
        x = self.act(x)

        return x