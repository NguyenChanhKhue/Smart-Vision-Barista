"""C3k tự viết bằng PyTorch. Giữ tên module để nạp trọng số Ultralytics."""
import torch
from torch import nn


class Conv(nn.Module):
    def __init__(self, cin, cout, k=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k//2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class InnerBottleneck(nn.Module):
    """Bên trong C3k, expansion của Bottleneck bằng 1."""
    def __init__(self, channels, shortcut, g, k):
        super().__init__()
        self.cv1 = Conv(channels, channels, k)
        self.cv2 = Conv(channels, channels, k, g)
        self.add = shortcut

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C3k(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        super().__init__()
        hidden = int(c2 * e)
        self.cv1 = Conv(c1, hidden)
        self.cv2 = Conv(c1, hidden)
        self.m = nn.Sequential(*(InnerBottleneck(hidden, shortcut, g, k)
                                 for _ in range(n)))
        self.cv3 = Conv(2 * hidden, c2)

    def stages(self, x):
        maps = {'Input': x}
        a = self.cv1(x)
        maps['A - cv1'] = a
        for i, block in enumerate(self.m, 1):
            a = block(a)
            maps[f'A - Bottleneck {i}'] = a
        b = self.cv2(x)
        maps['B - cv2'] = b
        merged = torch.cat((a, b), dim=1)
        maps['Concat'] = merged
        maps['Output'] = self.cv3(merged)
        return maps

    def forward(self, x):
        return self.stages(x)['Output']
