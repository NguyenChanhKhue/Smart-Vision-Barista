import torch
import torch.nn as nn


# ==========================================
# 1. Conv + BatchNorm
# Không sử dụng SiLU
# ==========================================

class ConvBN(nn.Module):

    def __init__(
        self,
        cin,
        cout,
        k=1,
        groups=1
    ):

        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=cin,
            out_channels=cout,
            kernel_size=k,
            stride=1,
            padding=k // 2,
            groups=groups,
            bias=False
        )

        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):

        x = self.conv(x)

        x = self.bn(x)

        return x


# ==========================================
# 2. Xây dựng Attention
# ==========================================

class Attention(nn.Module):

    def __init__(
        self,
        dim,
        num_heads=2,
        attn_ratio=0.5
    ):

        super().__init__()

        # Kiểm tra số head
        if num_heads < 1 or dim % num_heads:

            raise ValueError(
                "dim phải chia hết cho số head dương"
            )

        # Số lượng Attention Head
        self.num_heads = num_heads

        # Số chiều Value của mỗi Head
        self.head_dim = dim // num_heads

        # Số chiều Query và Key
        self.key_dim = int(
            self.head_dim * attn_ratio
        )

        if self.key_dim < 1:

            raise ValueError(
                "key_dim phải lớn hơn 0"
            )

        # Hệ số Scale
        self.scale = self.key_dim ** -0.5

        # Tổng số channel của Q, K, V
        width = (
            dim
            + 2 * self.key_dim * num_heads
        )

        # Conv tạo Query, Key, Value
        self.qkv = ConvBN(
            dim,
            width,
            k=1
        )

        # Positional Encoding
        # Depthwise Convolution
        self.pe = ConvBN(
            dim,
            dim,
            k=3,
            groups=dim
        )

        # Projection cuối cùng
        self.proj = ConvBN(
            dim,
            dim,
            k=1
        )

    # ======================================
    # 3. Forward Attention
    # ======================================

    def forward(
        self,
        x,
        return_weights=False
    ):

        # B: Batch size
        # C: Channels
        # H: Height
        # W: Width
        b, c, h, w = x.shape

        # Số vị trí trên feature map
        n = h * w

        # Chiều Query và Key
        d = self.key_dim

        # ----------------------------------
        # Bước 1: Tạo QKV
        # ----------------------------------

        qkv = self.qkv(x)

        # ----------------------------------
        # Bước 2: Chia thành nhiều Head
        # ----------------------------------

        z = qkv.reshape(
            b,
            self.num_heads,
            -1,
            n
        )

        # ----------------------------------
        # Bước 3: Tách Query, Key, Value
        # ----------------------------------

        q, k, v = z.split(
            [
                d,
                d,
                self.head_dim
            ],
            dim=2
        )

        # ----------------------------------
        # Bước 4: Tính Attention Scores
        # ----------------------------------

        scores = (
            q * self.scale
        ).transpose(-2, -1) @ k

        # ----------------------------------
        # Bước 5: Softmax
        # ----------------------------------

        weights = scores.softmax(
            dim=-1
        )

        # ----------------------------------
        # Bước 6: Tổng hợp Value
        # ----------------------------------

        context = (
            v @ weights.transpose(-2, -1)
        )

        # Khôi phục tensor 4 chiều
        context = context.reshape(
            b,
            c,
            h,
            w
        )

        # ----------------------------------
        # Bước 7: Positional Encoding
        # ----------------------------------

        local = self.pe(
            v.reshape(b, c, h, w)
        )

        # ----------------------------------
        # Bước 8: Cộng thông tin vị trí
        # ----------------------------------

        out = context + local

        # ----------------------------------
        # Bước 9: Projection
        # ----------------------------------

        out = self.proj(out)

        # Trả thêm Attention Weights
        # khi cần trực quan hóa
        if return_weights:

            return out, weights

        return out


# ==========================================
# 4. CHẠY THỬ ATTENTION
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    # Khởi tạo Attention
    model = Attention(
        dim=128,
        num_heads=2,
        attn_ratio=0.5
    )

    model.eval()

    # Tensor giả lập đầu vào Attention
    x = torch.randn(
        1,
        128,
        7,
        7
    )

    print("=" * 70)

    print("ATTENTION ARCHITECTURE")

    print("=" * 70)

    print(model)

    print("\n" + "=" * 70)

    print("ATTENTION CONFIGURATION")

    print("=" * 70)

    print("Number of heads:", model.num_heads)

    print("Head dimension:", model.head_dim)

    print("Key dimension:", model.key_dim)

    print("Scale:", model.scale)

    # --------------------------------------
    # Forward
    # --------------------------------------

    with torch.no_grad():

        output, weights = model(
            x,
            return_weights=True
        )

        # Lấy QKV để quan sát
        qkv = model.qkv(x)

        b, c, h, w = x.shape

        n = h * w

        z = qkv.reshape(
            b,
            model.num_heads,
            -1,
            n
        )

        q, k, v = z.split(
            [
                model.key_dim,
                model.key_dim,
                model.head_dim
            ],
            dim=2
        )

    # --------------------------------------
    # In kích thước tensor
    # --------------------------------------

    print("\n" + "=" * 70)

    print("TENSOR SHAPES")

    print("=" * 70)

    print("Input:", tuple(x.shape))

    print("QKV:", tuple(qkv.shape))

    print("Reshape:", tuple(z.shape))

    print("Query:", tuple(q.shape))

    print("Key:", tuple(k.shape))

    print("Value:", tuple(v.shape))

    print(
        "Attention weights:",
        tuple(weights.shape)
    )

    print("Output:", tuple(output.shape))

    # --------------------------------------
    # Tính số lượng tham số
    # --------------------------------------

    print("\n" + "=" * 70)

    print("PARAMETERS")

    print("=" * 70)

    qkv_params = sum(
        p.numel()
        for p in model.qkv.parameters()
    )

    pe_params = sum(
        p.numel()
        for p in model.pe.parameters()
    )

    proj_params = sum(
        p.numel()
        for p in model.proj.parameters()
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("QKV parameters:", qkv_params)

    print("PE parameters:", pe_params)

    print("Projection parameters:", proj_params)

    print("Total parameters:", total_params)

    # --------------------------------------
    # Kiểm tra tổng trọng số Attention
    # --------------------------------------

    print("\n" + "=" * 70)

    print("ATTENTION WEIGHTS CHECK")

    print("=" * 70)

    sums = weights.sum(dim=-1)

    print("Minimum row sum:", sums.min().item())

    print("Maximum row sum:", sums.max().item())

    torch.testing.assert_close(
        sums,
        torch.ones_like(sums)
    )

    print("Softmax check: PASS")

    # Kiểm tra kích thước đầu ra
    assert output.shape == x.shape

    print("Output shape check: PASS")

    # --------------------------------------
    # Quan sát Attention vị trí trung tâm
    # --------------------------------------

    print("\n" + "=" * 70)

    print("HEAD 0 - CENTER POSITION")

    print("=" * 70)

    center_attention = weights[
        0,
        0,
        24
    ].reshape(7, 7)

    print(center_attention)

    print(
        "\nTotal attention:",
        center_attention.sum().item()
    )

    print("\nATTENTION FORWARD COMPLETED")