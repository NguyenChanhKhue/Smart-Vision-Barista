import torch
import torch.nn as nn

from attention import Attention, ConvBN


# ==========================================
# 1. Conv + BatchNorm + SiLU
# ==========================================

class Expand(ConvBN):

    def forward(self, x):

        x = super().forward(x)

        return torch.nn.functional.silu(x)


# ==========================================
# 2. Xây dựng PSABlock
# ==========================================

class PSABlock(nn.Module):

    def __init__(
        self,
        c=128,
        attn_ratio=0.5,
        num_heads=2,
        shortcut=True
    ):

        super().__init__()

        # Multi-Head Attention
        self.attn = Attention(
            dim=c,
            num_heads=num_heads,
            attn_ratio=attn_ratio
        )

        # Feed Forward Network
        self.ffn = nn.Sequential(

            # Tăng số channel
            Expand(c, 2 * c),

            # Giảm số channel
            ConvBN(2 * c, c)
        )

        # Bật hoặc tắt Shortcut
        self.add = shortcut

    # ======================================
    # 3. Lưu tensor trung gian
    # ======================================

    def stages(self, x):

        # Attention
        a = self.attn(x)

        # Shortcut thứ nhất
        u = x + a if self.add else a

        # FFN Conv thứ nhất
        hidden = self.ffn[0](u)

        # FFN Conv thứ hai
        f = self.ffn[1](hidden)

        # Shortcut thứ hai
        y = u + f if self.add else f

        return {

            "Input": x,

            "Attention": a,

            "After attention": u,

            "FFN hidden": hidden,

            "FFN": f,

            "Output": y
        }

    # ======================================
    # 4. Forward
    # ======================================

    def forward(self, x):

        # Attention + Shortcut
        if self.add:
            x = x + self.attn(x)
        else:
            x = self.attn(x)

        # FFN + Shortcut
        if self.add:
            x = x + self.ffn(x)
        else:
            x = self.ffn(x)

        return x


# ==========================================
# 5. Chạy thử
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    model = PSABlock(
        c=128,
        attn_ratio=0.5,
        num_heads=2,
        shortcut=True
    ).eval()

    x = torch.randn(1, 128, 7, 7)

    print("=" * 70)
    print("PSABLOCK ARCHITECTURE")
    print("=" * 70)

    print(model)

    with torch.inference_mode():

        stages = model.stages(x)

        output = model(x)

        torch.testing.assert_close(
            output,
            stages["Output"]
        )

    print("\n" + "=" * 70)
    print("TENSOR SHAPES")
    print("=" * 70)

    for name, tensor in stages.items():

        print(
            f"{name:<25} {tuple(tensor.shape)}"
        )

    print("\n" + "=" * 70)
    print("PARAMETERS")
    print("=" * 70)

    for name, module in [

        ("Attention", model.attn),

        ("FFN Conv 1", model.ffn[0]),

        ("FFN Conv 2", model.ffn[1]),

        ("FFN Total", model.ffn),

        ("PSABlock Total", model)

    ]:

        params = sum(
            p.numel()
            for p in module.parameters()
        )

        print(f"{name:<25} {params}")

    print("\nFORWARD CHECK: PASS")