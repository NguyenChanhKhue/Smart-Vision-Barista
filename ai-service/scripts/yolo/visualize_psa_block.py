import torch
import matplotlib.pyplot as plt

from pathlib import Path

from psa_block import PSABlock


OUTPUT_DIR = Path("runs/yolo_lab/psa_block")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 1. Chuyển tensor thành feature map
# ==========================================

def to_feature_map(tensor):

    return (
        tensor[0]
        .abs()
        .mean(dim=0)
        .cpu()
        .numpy()
    )


# ==========================================
# 2. In thống kê
# ==========================================

def print_statistics(name, tensor):

    print(f"\n{name}")

    print("-" * 50)

    print("Shape:", tuple(tensor.shape))

    print("Mean:", round(tensor.mean().item(), 6))

    print("Std:", round(tensor.std().item(), 6))

    print("Min:", round(tensor.min().item(), 6))

    print("Max:", round(tensor.max().item(), 6))


# ==========================================
# 3. Trực quan hóa từng giai đoạn
# ==========================================

def visualize_stages(stages, mode, filename):

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 11),
        constrained_layout=True
    )

    fig.suptitle(
        f"PSABlock - Shortcut = {mode}",
        fontsize=20,
        fontweight="bold"
    )

    for ax, (name, tensor) in zip(
        axes.flat,
        stages.items()
    ):

        data = to_feature_map(tensor)

        im = ax.imshow(
            data,
            cmap="viridis"
        )

        ax.set_title(
            f"{name}\n"
            f"{tuple(tensor.shape)}",
            fontsize=13
        )

        ax.axis("off")

        fig.colorbar(
            im,
            ax=ax,
            shrink=0.8
        )

        print_statistics(
            name,
            tensor
        )

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nSaved:", path.resolve())


# ==========================================
# 4. So sánh bật và tắt Shortcut
# ==========================================

def compare_shortcut(on, off):

    fig, axes = plt.subplots(
        2,
        6,
        figsize=(26, 9),
        constrained_layout=True
    )

    fig.suptitle(
        "PSABlock - Shortcut ON vs OFF",
        fontsize=20,
        fontweight="bold"
    )

    for col, name in enumerate(on.keys()):

        data_on = to_feature_map(
            on[name]
        )

        data_off = to_feature_map(
            off[name]
        )

        vmax = max(
            data_on.max(),
            data_off.max()
        )

        for row, data in enumerate(
            [data_on, data_off]
        ):

            ax = axes[row, col]

            im = ax.imshow(
                data,
                cmap="viridis",
                vmin=0,
                vmax=vmax
            )

            mode = "ON" if row == 0 else "OFF"

            ax.set_title(
                f"{name}\nShortcut {mode}"
            )

            ax.axis("off")

        fig.colorbar(
            im,
            ax=axes[:, col],
            location="bottom",
            shrink=0.8
        )

    path = OUTPUT_DIR / "03_compare_shortcut.png"

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nSaved:", path.resolve())


# ==========================================
# 5. MAIN
# ==========================================

@torch.inference_mode()
def main():

    torch.manual_seed(42)

    model = PSABlock(
        c=128,
        num_heads=2,
        attn_ratio=0.5,
        shortcut=True
    ).eval()

    x = torch.randn(
        1,
        128,
        7,
        7
    )

    # --------------------------------------
    # Bật Shortcut
    # --------------------------------------

    model.add = True

    stages_on = model.stages(x)

    torch.testing.assert_close(
        stages_on["Output"],
        model(x)
    )

    print("=" * 70)

    print("PSABLOCK - SHORTCUT ON")

    print("=" * 70)

    visualize_stages(
        stages_on,
        True,
        "01_psa_forward.png"
    )

    # --------------------------------------
    # Tắt Shortcut
    # --------------------------------------

    model.add = False

    stages_off = model.stages(x)

    torch.testing.assert_close(
        stages_off["Output"],
        model(x)
    )

    print("\n" + "=" * 70)

    print("PSABLOCK - SHORTCUT OFF")

    print("=" * 70)

    visualize_stages(
        stages_off,
        False,
        "02_psa_no_shortcut.png"
    )

    # --------------------------------------
    # So sánh
    # --------------------------------------

    compare_shortcut(
        stages_on,
        stages_off
    )

    difference = (
        stages_on["Output"]
        - stages_off["Output"]
    ).abs()

    print("\n" + "=" * 70)

    print("SHORTCUT COMPARISON")

    print("=" * 70)

    print(
        "Mean absolute difference:",
        difference.mean().item()
    )

    print(
        "Max absolute difference:",
        difference.max().item()
    )

    print("\nVISUALIZATION COMPLETED")


if __name__ == "__main__":

    main()