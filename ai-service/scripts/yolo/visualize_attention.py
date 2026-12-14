import torch
import matplotlib.pyplot as plt

from pathlib import Path
from attention import Attention


OUTPUT_DIR = Path("runs/yolo_lab/attention")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# Lấy Q, K, V
# ==========================================

def extract_qkv(model, x):

    b, c, h, w = x.shape
    n = h * w

    qkv = model.qkv(x)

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

    return q, k, v


# ==========================================
# Lưu ảnh
# ==========================================

def save_figure(fig, filename):

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path.resolve())


# ==========================================
# 1. Trực quan hóa Q, K, V
# ==========================================

def visualize_qkv(q, k, v):

    heads = q.shape[1]

    fig, axes = plt.subplots(
        heads,
        3,
        figsize=(18, 5 * heads),
        squeeze=False,
        constrained_layout=True
    )

    fig.suptitle(
        "Query - Key - Value",
        fontsize=20,
        fontweight="bold"
    )

    tensors = [
        ("Query", q),
        ("Key", k),
        ("Value", v)
    ]

    for head in range(heads):

        for col, (name, tensor) in enumerate(tensors):

            data = tensor[0, head].cpu().numpy()

            ax = axes[head, col]

            im = ax.imshow(
                data,
                cmap="coolwarm",
                aspect="auto"
            )

            ax.set_title(
                f"Head {head} - {name}\n"
                f"Shape: {data.shape}"
            )

            ax.set_xlabel("Spatial position")

            ax.set_ylabel("Feature dimension")

            fig.colorbar(im, ax=ax, shrink=0.8)

    save_figure(fig, "01_qkv.png")


# ==========================================
# 2. Attention Matrix
# ==========================================

def visualize_attention_matrix(weights):

    heads = weights.shape[1]

    fig, axes = plt.subplots(
        1,
        heads,
        figsize=(8 * heads, 7),
        squeeze=False,
        constrained_layout=True
    )

    fig.suptitle(
        "Attention Matrix",
        fontsize=20,
        fontweight="bold"
    )

    vmax = weights.max().item()

    for head in range(heads):

        data = weights[0, head].cpu().numpy()

        ax = axes[0, head]

        im = ax.imshow(
            data,
            cmap="viridis",
            vmin=0,
            vmax=vmax
        )

        ax.set_title(
            f"Head {head} - {data.shape}"
        )

        ax.set_xlabel("Key position")

        ax.set_ylabel("Query position")

        fig.colorbar(im, ax=ax, shrink=0.8)

    save_figure(
        fig,
        "02_attention_matrix.png"
    )


# ==========================================
# 3. Attention tại vị trí trung tâm
# ==========================================

def visualize_center(weights, h, w):

    heads = weights.shape[1]

    center = (h // 2) * w + (w // 2)

    fig, axes = plt.subplots(
        1,
        heads,
        figsize=(8 * heads, 7),
        squeeze=False,
        constrained_layout=True
    )

    fig.suptitle(
        f"Center Attention - Query {center}",
        fontsize=18,
        fontweight="bold"
    )

    vmax = weights[0, :, center].max().item()

    for head in range(heads):

        data = weights[
            0, head, center
        ].reshape(h, w).cpu().numpy()

        ax = axes[0, head]

        im = ax.imshow(
            data,
            cmap="YlOrRd",
            vmin=0,
            vmax=vmax
        )

        for row in range(h):

            for col in range(w):

                value = data[row, col]

                ax.text(
                    col,
                    row,
                    f"{value:.4f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=(
                        "white"
                        if value > vmax * 0.65
                        else "black"
                    )
                )

        ax.set_title(
            f"Head {head}\n"
            f"Sum = {data.sum():.6f}"
        )

        fig.colorbar(im, ax=ax, shrink=0.8)

    save_figure(
        fig,
        "03_center_attention.png"
    )


# ==========================================
# 4. So sánh các vị trí Query khác nhau
# ==========================================

def visualize_positions(weights, h, w):

    positions = [

        0,

        w - 1,

        (h // 2) * w + w // 2,

        (h - 1) * w,

        h * w - 1
    ]

    heads = weights.shape[1]

    fig, axes = plt.subplots(
        heads,
        len(positions),
        figsize=(22, 5 * heads),
        squeeze=False,
        constrained_layout=True
    )

    fig.suptitle(
        "Attention at Different Query Positions",
        fontsize=20,
        fontweight="bold"
    )

    vmax = weights[0, :, positions, :].max().item()

    for head in range(heads):

        for col, position in enumerate(positions):

            data = weights[
                0, head, position
            ].reshape(h, w).cpu().numpy()

            ax = axes[head, col]

            im = ax.imshow(
                data,
                cmap="viridis",
                vmin=0,
                vmax=vmax
            )

            row = position // w

            column = position % w

            # Đánh dấu vị trí Query
            ax.scatter(
                column,
                row,
                marker="x",
                color="red",
                s=100,
                linewidths=3
            )

            ax.set_title(
                f"Head {head}\n"
                f"Query {position}"
            )

            ax.axis("off")

    fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        shrink=0.7
    )

    save_figure(
        fig,
        "04_attention_positions.png"
    )


# ==========================================
# 5. Trực quan hóa quá trình Forward
# ==========================================

def visualize_forward(x, context, pe, output):

    tensors = [

        ("Input", x),

        ("Attention Context", context),

        ("Positional Encoding", pe),

        ("Output", output)
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 12),
        constrained_layout=True
    )

    fig.suptitle(
        "Attention Forward Process",
        fontsize=20,
        fontweight="bold"
    )

    for ax, (name, tensor) in zip(
        axes.flat,
        tensors
    ):

        data = (
            tensor[0]
            .abs()
            .mean(dim=0)
            .cpu()
            .numpy()
        )

        im = ax.imshow(
            data,
            cmap="viridis"
        )

        ax.set_title(
            f"{name}\n"
            f"{tuple(tensor.shape)}"
        )

        ax.axis("off")

        fig.colorbar(im, ax=ax, shrink=0.8)

    save_figure(
        fig,
        "05_attention_forward.png"
    )


# ==========================================
# MAIN
# ==========================================

@torch.inference_mode()
def main():

    torch.manual_seed(42)

    model = Attention(
        dim=128,
        num_heads=2,
        attn_ratio=0.5
    ).eval()

    x = torch.randn(1, 128, 7, 7)

    b, c, h, w = x.shape

    output, weights = model(
        x,
        return_weights=True
    )

    q, k, v = extract_qkv(model, x)

    context = (
        v @ weights.transpose(-2, -1)
    ).reshape(b, c, h, w)

    pe = model.pe(
        v.reshape(b, c, h, w)
    )

    # Kiểm tra lại forward
    reconstructed = model.proj(context + pe)

    torch.testing.assert_close(
        reconstructed,
        output
    )

    print("=" * 60)
    print("ATTENTION VISUALIZATION")
    print("=" * 60)

    print("Input:", tuple(x.shape))
    print("Query:", tuple(q.shape))
    print("Key:", tuple(k.shape))
    print("Value:", tuple(v.shape))
    print("Weights:", tuple(weights.shape))
    print("Context:", tuple(context.shape))
    print("PE:", tuple(pe.shape))
    print("Output:", tuple(output.shape))

    for head in range(model.num_heads):

        data = weights[0, head]

        print(f"\nHEAD {head}")

        print("Mean:", data.mean().item())
        print("Std:", data.std().item())
        print("Min:", data.min().item())
        print("Max:", data.max().item())

        print(
            "Center sum:",
            data[24].sum().item()
        )

        print(
            "Center top attention index:",
            data[24].argmax().item()
        )

    visualize_qkv(q, k, v)

    visualize_attention_matrix(weights)

    visualize_center(weights, h, w)

    visualize_positions(weights, h, w)

    visualize_forward(x, context, pe, output)

    print("\nVISUALIZATION COMPLETED")


if __name__ == "__main__":

    main()