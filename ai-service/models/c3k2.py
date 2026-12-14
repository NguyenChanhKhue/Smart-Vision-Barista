import torch
import torch.nn as nn

# Tái sử dụng các thành phần đã viết
from c3k import Conv, C3k


# ==========================================
# 1. Bottleneck sử dụng trong C3k2
# ==========================================
class Bottleneck(nn.Module):

    def __init__(
        self,
        c1,
        c2,
        shortcut=True,
        g=1,
        e=0.5
    ):
        super().__init__()

        hidden = int(c2 * e)

        self.cv1 = Conv(
            c1,
            hidden,
            k=3
        )

        self.cv2 = Conv(
            hidden,
            c2,
            k=3,
            groups=g
        )

        self.add = shortcut and c1 == c2

    def forward(self, x):

        y = self.cv1(x)

        y = self.cv2(y)

        if self.add:
            return x + y

        return y


# ==========================================
# 2. Xây dựng C3k2
# ==========================================
class C3k2(nn.Module):

    def __init__(
        self,
        c1,
        c2,
        n=1,
        c3k=False,
        e=0.5,
        g=1,
        shortcut=True
    ):
        super().__init__()

        # Tính hidden channel
        self.c = int(c2 * e)

        # Lưu chế độ hoạt động
        self.use_c3k = c3k

        # Conv đầu tiên
        self.cv1 = Conv(
            c1,
            2 * self.c
        )

        # Conv cuối cùng
        self.cv2 = Conv(
            (2 + n) * self.c,
            c2
        )

        # Danh sách module
        self.m = nn.ModuleList()

        for _ in range(n):

            if c3k:

                block = C3k(
                    c1=self.c,
                    c2=self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g
                )

            else:

                block = Bottleneck(
                    c1=self.c,
                    c2=self.c,
                    shortcut=shortcut,
                    g=g
                )

            self.m.append(block)

    # ======================================
    # Forward
    # ======================================
    def forward(self, x):

        # Bước 1: Conv
        x = self.cv1(x)

        # Bước 2: Chia tensor
        a, b = x.chunk(2, dim=1)

        # Bước 3: Lưu hai tensor
        y = [a, b]

        # Bước 4: Đi qua các block
        for block in self.m:

            output = block(y[-1])

            y.append(output)

        # Bước 5: Ghép tensor
        merged = torch.cat(y, dim=1)

        # Bước 6: Conv cuối
        output = self.cv2(merged)

        return output

    # ======================================
    # Lấy tensor từng giai đoạn
    # ======================================
    def stages(self, x):

        maps = {}

        maps["Input"] = x

        x = self.cv1(x)

        maps["Conv 1"] = x

        a, b = x.chunk(2, dim=1)

        maps["Chunk A"] = a

        maps["Chunk B"] = b

        y = [a, b]

        for i, block in enumerate(self.m, 1):

            result = block(y[-1])

            y.append(result)

            if self.use_c3k:

                maps[f"C3k {i}"] = result

            else:

                maps[f"Bottleneck {i}"] = result

        merged = torch.cat(y, dim=1)

        maps["Concat"] = merged

        output = self.cv2(merged)

        maps["Output"] = output

        return maps


# ==========================================
# 3. Chạy thử
# ==========================================
if __name__ == "__main__":

    torch.manual_seed(42)

    x = torch.randn(1, 32, 56, 56)

    # Thử cả hai chế độ
    for mode in [False, True]:

        print("\n" + "=" * 60)

        print(f"C3k2 - c3k = {mode}")

        print("=" * 60)

        model = C3k2(
            c1=32,
            c2=64,
            n=2,
            c3k=mode,
            e=0.5
        )

        model.eval()

        print(model)

        with torch.no_grad():

            stages = model.stages(x)

            output = model(x)

            torch.testing.assert_close(
                output,
                stages["Output"]
            )

        print("\nTENSOR SHAPES")

        print("-" * 60)

        for name, tensor in stages.items():

            print(
                f"{name:25s}"
                f"shape = {tuple(tensor.shape)}"
            )

        total_params = sum(
            p.numel()
            for p in model.parameters()
        )

        print("\nTotal parameters:", total_params)

        print("Forward consistency: PASS")