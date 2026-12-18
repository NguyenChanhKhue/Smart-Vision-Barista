import torch
import torch.nn as nn

from psa_block import PSABlock, Expand


# ==========================================
# 1. Xây dựng C2PSA
# ==========================================

class C2PSA(nn.Module):

    def __init__(
        self,
        c1=256,
        c2=256,
        n=1,
        e=0.5
    ):

        super().__init__()

        # C2PSA yêu cầu số channel
        # đầu vào và đầu ra bằng nhau
        assert c1 == c2

        # Hidden channels
        self.c = int(c1 * e)

        # Conv đầu tiên
        self.cv1 = Expand(
            c1,
            2 * self.c
        )

        # Conv cuối cùng
        self.cv2 = Expand(
            2 * self.c,
            c1
        )

        # Số Attention Head
        num_heads = max(
            self.c // 64,
            1
        )

        # Tạo n PSABlock
        self.m = nn.Sequential(

            *(
                PSABlock(
                    c=self.c,
                    attn_ratio=0.5,
                    num_heads=num_heads,
                    shortcut=True
                )

                for _ in range(n)
            )
        )

    # ======================================
    # 2. Forward
    # ======================================

    def forward(self, x):

        # Bước 1: Conv đầu tiên
        x = self.cv1(x)

        # Bước 2: Chia tensor
        a, b = x.split(
            (self.c, self.c),
            dim=1
        )

        # Bước 3: Nhánh B đi qua PSABlock
        b = self.m(b)

        # Bước 4: Ghép hai nhánh
        merged = torch.cat(
            (a, b),
            dim=1
        )

        # Bước 5: Conv cuối cùng
        output = self.cv2(merged)

        return output

    # ======================================
    # 3. Lưu tensor trung gian
    # ======================================

    def stages(self, x):

        maps = {}

        maps["Input"] = x

        x = self.cv1(x)

        maps["CV1"] = x

        a, b = x.split(
            (self.c, self.c),
            dim=1
        )

        maps["Branch A"] = a

        maps["Branch B"] = b

        for i, block in enumerate(
            self.m,
            start=1
        ):

            b = block(b)

            maps[f"PSABlock {i}"] = b

        merged = torch.cat(
            (a, b),
            dim=1
        )

        maps["Concat"] = merged

        output = self.cv2(merged)

        maps["Output"] = output

        return maps


# ==========================================
# 4. Tính số lượng tham số
# ==========================================

def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


# ==========================================
# 5. Chạy thử
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    model = C2PSA(
        c1=256,
        c2=256,
        n=1,
        e=0.5
    ).eval()

    x = torch.randn(
        1,
        256,
        7,
        7
    )

    print("=" * 70)

    print("C2PSA ARCHITECTURE")

    print("=" * 70)

    print(model)

    with torch.inference_mode():

        output = model(x)

        stages = model.stages(x)

        # Kiểm tra forward
        torch.testing.assert_close(
            output,
            stages["Output"]
        )

    print("\n" + "=" * 70)

    print("TENSOR SHAPES")

    print("=" * 70)

    for name, tensor in stages.items():

        print(
            f"{name:<25}"
            f"{tuple(tensor.shape)}"
        )

    print("\n" + "=" * 70)

    print("PARAMETERS")

    print("=" * 70)

    print(
        "CV1 parameters:",
        count_parameters(model.cv1)
    )

    print(
        "PSABlock parameters:",
        count_parameters(model.m)
    )

    print(
        "CV2 parameters:",
        count_parameters(model.cv2)
    )

    print(
        "Total parameters:",
        count_parameters(model)
    )

    print("\nFORWARD CHECK: PASS")