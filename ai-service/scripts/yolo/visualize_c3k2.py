import torch
import matplotlib.pyplot as plt

from pathlib import Path

from c3k2 import C3k2


# ==========================================
# 1. Thư mục lưu kết quả
# ==========================================
OUTPUT_DIR = Path("runs/yolo_lab/c3k2")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. Tính tổng số tham số
# ==========================================
def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


# ==========================================
# 3. Chuyển tensor thành feature map 2D
# ==========================================
def to_feature_map(tensor):

    # Bỏ chiều batch
    feature = tensor[0]

    # Lấy giá trị tuyệt đối
    feature = feature.abs()

    # Trung bình theo chiều channel
    feature = feature.mean(dim=0)

    # Chuyển sang numpy
    return feature.detach().cpu().numpy()


# ==========================================
# 4. In thống kê tensor
# ==========================================
def print_statistics(name, tensor):

    print(f"\n{name}")

    print("-" * 45)

    print("Shape:", tuple(tensor.shape))

    print(
        "Mean:",
        round(tensor.mean().item(), 6)
    )

    print(
        "Std:",
        round(tensor.std().item(), 6)
    )

    print(
        "Min:",
        round(tensor.min().item(), 6)
    )

    print(
        "Max:",
        round(tensor.max().item(), 6)
    )


# ==========================================
# 5. Trực quan hóa từng giai đoạn C3k2
# ==========================================
@torch.inference_mode()
def visualize_stages(model, x, mode, filename):

    # Lấy tensor trung gian
    maps = model.stages(x)

    # Tạo 2 hàng, 4 cột
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(20, 10),
        constrained_layout=True
    )

    fig.suptitle(
        f"C3k2 Architecture - c3k={mode}",
        fontsize=20,
        fontweight="bold"
    )

    print("\n" + "=" * 70)

    print(f"C3k2 - c3k={mode}")

    print("=" * 70)

    # Duyệt từng tensor
    for ax, (name, tensor) in zip(
        axes.flat,
        maps.items()
    ):

        # Chuyển tensor thành ảnh 2D
        feature = to_feature_map(tensor)

        # Vẽ ảnh
        im = ax.imshow(
            feature,
            cmap="viridis"
        )

        # Hiển thị tên và shape
        ax.set_title(
            f"{name}\n"
            f"{tuple(tensor.shape)}",
            fontsize=12
        )

        ax.axis("off")

        # Thanh biểu diễn cường độ
        fig.colorbar(
            im,
            ax=ax,
            shrink=0.7
        )

        # In thống kê
        print_statistics(
            name,
            tensor
        )

    # Tính số tham số
    total_params = count_parameters(model)

    print("\nTotal parameters:", total_params)

    # Lưu ảnh
    save_path = OUTPUT_DIR / filename

    fig.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nSaved:", save_path.resolve())

    return maps


# ==========================================
# 6. So sánh hai chế độ C3k2
# ==========================================
@torch.inference_mode()
def compare_models(
    x,
    model_false,
    model_true
):

    # Forward
    output_false = model_false(x)

    output_true = model_true(x)

    # Tính độ chênh lệch
    difference = (
        output_false - output_true
    ).abs()

    # Chuyển thành feature map
    input_map = to_feature_map(x)

    false_map = to_feature_map(output_false)

    true_map = to_feature_map(output_true)

    diff_map = to_feature_map(difference)

    # Tạo biểu đồ
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 12),
        constrained_layout=True
    )

    fig.suptitle(
        "C3k2 Comparison - Random Weights",
        fontsize=20,
        fontweight="bold"
    )

    # Dùng chung thang màu cho hai output
    vmin = min(
        false_map.min(),
        true_map.min()
    )

    vmax = max(
        false_map.max(),
        true_map.max()
    )

    # ======================================
    # Ảnh 1: Input
    # ======================================
    im1 = axes[0, 0].imshow(
        input_map,
        cmap="viridis"
    )

    axes[0, 0].set_title(
        f"Input\n{tuple(x.shape)}"
    )

    axes[0, 0].axis("off")

    fig.colorbar(
        im1,
        ax=axes[0, 0],
        shrink=0.8
    )

    # ======================================
    # Ảnh 2: Output False
    # ======================================
    im2 = axes[0, 1].imshow(
        false_map,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax
    )

    axes[0, 1].set_title(
        "C3k2 - c3k=False\n"
        f"Params: {count_parameters(model_false):,}"
    )

    axes[0, 1].axis("off")

    fig.colorbar(
        im2,
        ax=axes[0, 1],
        shrink=0.8
    )

    # ======================================
    # Ảnh 3: Output True
    # ======================================
    im3 = axes[1, 0].imshow(
        true_map,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax
    )

    axes[1, 0].set_title(
        "C3k2 - c3k=True\n"
        f"Params: {count_parameters(model_true):,}"
    )

    axes[1, 0].axis("off")

    fig.colorbar(
        im3,
        ax=axes[1, 0],
        shrink=0.8
    )

    # ======================================
    # Ảnh 4: Difference
    # ======================================
    im4 = axes[1, 1].imshow(
        diff_map,
        cmap="hot"
    )

    axes[1, 1].set_title(
        "Mean Absolute Difference"
    )

    axes[1, 1].axis("off")

    fig.colorbar(
        im4,
        ax=axes[1, 1],
        shrink=0.8
    )

    # Lưu ảnh
    save_path = OUTPUT_DIR / "03_compare_c3k2.png"

    fig.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ======================================
    # In kết quả so sánh
    # ======================================
    print("\n" + "=" * 70)

    print("C3K2 COMPARISON")

    print("=" * 70)

    params_false = count_parameters(
        model_false
    )

    params_true = count_parameters(
        model_true
    )

    print("C3k=False parameters:", params_false)

    print("C3k=True parameters:", params_true)

    print(
        "Parameter difference:",
        params_true - params_false
    )

    print(
        "Mean absolute difference:",
        difference.mean().item()
    )

    print(
        "Max absolute difference:",
        difference.max().item()
    )

    print("\nSaved:", save_path.resolve())


# ==========================================
# 7. Hàm main
# ==========================================
def main():

    # Cố định giá trị ngẫu nhiên
    torch.manual_seed(42)

    # Tạo tensor đầu vào
    x = torch.randn(
        1,
        32,
        56,
        56
    )

    # ======================================
    # Model 1: Sử dụng Bottleneck
    # ======================================
    model_false = C3k2(
        c1=32,
        c2=64,
        n=2,
        c3k=False,
        e=0.5
    )

    model_false.eval()

    # ======================================
    # Model 2: Sử dụng C3k
    # ======================================
    model_true = C3k2(
        c1=32,
        c2=64,
        n=2,
        c3k=True,
        e=0.5
    )

    model_true.eval()

    # ======================================
    # Trực quan hóa model False
    # ======================================
    visualize_stages(
        model_false,
        x,
        False,
        "01_c3k2_false.png"
    )

    # ======================================
    # Trực quan hóa model True
    # ======================================
    visualize_stages(
        model_true,
        x,
        True,
        "02_c3k2_true.png"
    )

    # ======================================
    # So sánh hai model
    # ======================================
    compare_models(
        x,
        model_false,
        model_true
    )

    print("\n" + "=" * 70)

    print("VISUALIZATION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":

    main()