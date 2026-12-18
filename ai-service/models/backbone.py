import torch
import torch.nn as nn

from c3k2 import C3k2
from c2psa import C2PSA


# ==========================================
# 1. Conv hỗ trợ Stride
# ==========================================

class Conv(nn.Module):

    def __init__(
        self,
        c1,
        c2,
        k=3,
        s=1,
        p=None,
        g=1
    ):

        super().__init__()

        if p is None:
            p = k // 2

        self.conv = nn.Conv2d(
            in_channels=c1,
            out_channels=c2,
            kernel_size=k,
            stride=s,
            padding=p,
            groups=g,
            bias=False
        )

        self.bn = nn.BatchNorm2d(c2)

        self.act = nn.SiLU()

    def forward(self, x):

        x = self.conv(x)

        x = self.bn(x)

        x = self.act(x)

        return x


# ==========================================
# 2. Xây dựng Backbone YOLO11n-cls
# ==========================================

class YOLO11Backbone(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = nn.ModuleList([

            # ------------------------------
            # Layer 0
            # 3x224x224 -> 16x112x112
            # ------------------------------
            Conv(
                c1=3,
                c2=16,
                k=3,
                s=2
            ),

            # ------------------------------
            # Layer 1
            # 16x112x112 -> 32x56x56
            # ------------------------------
            Conv(
                c1=16,
                c2=32,
                k=3,
                s=2
            ),

            # ------------------------------
            # Layer 2
            # 32x56x56 -> 64x56x56
            # ------------------------------
            C3k2(
                c1=32,
                c2=64,
                n=1,
                c3k=False,
                e=0.25
            ),

            # ------------------------------
            # Layer 3
            # 64x56x56 -> 64x28x28
            # ------------------------------
            Conv(
                c1=64,
                c2=64,
                k=3,
                s=2
            ),

            # ------------------------------
            # Layer 4
            # 64x28x28 -> 128x28x28
            # ------------------------------
            C3k2(
                c1=64,
                c2=128,
                n=1,
                c3k=False,
                e=0.25
            ),

            # ------------------------------
            # Layer 5
            # 128x28x28 -> 128x14x14
            # ------------------------------
            Conv(
                c1=128,
                c2=128,
                k=3,
                s=2
            ),

            # ------------------------------
            # Layer 6
            # 128x14x14 -> 128x14x14
            # ------------------------------
            C3k2(
                c1=128,
                c2=128,
                n=1,
                c3k=True,
                e=0.5
            ),

            # ------------------------------
            # Layer 7
            # 128x14x14 -> 256x7x7
            # ------------------------------
            Conv(
                c1=128,
                c2=256,
                k=3,
                s=2
            ),

            # ------------------------------
            # Layer 8
            # 256x7x7 -> 256x7x7
            # ------------------------------
            C3k2(
                c1=256,
                c2=256,
                n=1,
                c3k=True,
                e=0.5
            ),

            # ------------------------------
            # Layer 9
            # 256x7x7 -> 256x7x7
            # ------------------------------
            C2PSA(
                c1=256,
                c2=256,
                n=1,
                e=0.5
            )
        ])

    # ======================================
    # 3. Forward toàn bộ Backbone
    # ======================================

    def forward(self, x):

        for layer in self.model:

            x = layer(x)

        return x

    # ======================================
    # 4. Lấy output của từng layer
    # ======================================

    def stages(self, x):

        features = {}

        for index, layer in enumerate(
            self.model
        ):

            x = layer(x)

            features[index] = x

        return features

    # ======================================
    # 5. Nạp trọng số Backbone từ YOLO
    # ======================================

    def load_from_yolo(self, original_model):

        for index, layer in enumerate(
            self.model
        ):

            original_layer = (
                original_model.model[index]
            )

            # Sao chép trọng số
            layer.load_state_dict(
                original_layer.state_dict(),
                strict=True
            )

            # Đồng bộ eps và momentum của BN
            original_modules = dict(
                original_layer.named_modules()
            )

            for name, module in layer.named_modules():

                if isinstance(module, nn.BatchNorm2d):

                    source_bn = original_modules[name]

                    module.eps = source_bn.eps

                    module.momentum = source_bn.momentum

            print(
                f"Layer {index} "
                f"{type(layer).__name__}: "
                f"weights loaded"
            )

        return self


# ==========================================
# 6. Tính số tham số
# ==========================================

def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


# ==========================================
# 7. Chạy thử
# ==========================================

@torch.inference_mode()
def main():

    torch.manual_seed(42)

    model = YOLO11Backbone().eval()

    x = torch.randn(
        1,
        3,
        224,
        224
    )

    print("=" * 90)

    print("MANUAL YOLO11 BACKBONE")

    print("=" * 90)

    print(
        f"{'Layer':<10}"
        f"{'Module':<15}"
        f"{'Input':<25}"
        f"{'Output':<25}"
        f"{'Params':<15}"
    )

    print("-" * 90)

    current = x

    for index, layer in enumerate(model.model):

        input_shape = tuple(current.shape)

        current = layer(current)

        output_shape = tuple(current.shape)

        params = count_parameters(layer)

        print(
            f"{index:<10}"
            f"{type(layer).__name__:<15}"
            f"{str(input_shape):<25}"
            f"{str(output_shape):<25}"
            f"{params:<15}"
        )

    # Kiểm tra forward
    output = model(x)

    torch.testing.assert_close(
        output,
        current
    )

    # Kiểm tra output cuối cùng
    assert output.shape == (
        1, 256, 7, 7
    )

    print("\n" + "=" * 70)

    print("BACKBONE SUMMARY")

    print("=" * 70)

    print("Total layers:", len(model.model))

    print(
        "Total parameters:",
        count_parameters(model)
    )

    print("Input shape:", tuple(x.shape))

    print("Output shape:", tuple(output.shape))

    print("Output elements:", output.numel())

    print("Output mean:", output.mean().item())

    print("Output std:", output.std().item())

    print("\nBACKBONE FORWARD: PASS")


if __name__ == "__main__":

    main()