import torch
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from torchvision import transforms

from ultralytics import YOLO

from ultralytics.nn.modules.block import (
    Attention as OriginalAttention
)


# ==========================================
# CẤU HÌNH
# ==========================================

AI_DIR = Path(__file__).resolve().parents[2]
ROOT = AI_DIR.parent

MODEL_PATH = (
    ROOT
    / "runs/classify/runs/vision"
    / "drinks_smoke/weights/best.pt"
)

IMAGE_PATH = AI_DIR / "samples/drink.png"

IMAGE_SIZE = 224

DEVICE = "cpu"

OUTPUT_DIR = Path(
    "runs/yolo_lab/inspect_attention"
)


# ==========================================
# 1. Đọc ảnh
# ==========================================

def load_image(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")

    transform = transforms.Compose([

        transforms.Resize(IMAGE_SIZE),

        transforms.CenterCrop(IMAGE_SIZE),

        transforms.ToTensor()
    ])

    x = transform(image).unsqueeze(0)

    return x.to(DEVICE)


# ==========================================
# 2. Tính số tham số
# ==========================================

def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


# ==========================================
# 3. Tính Q, K, V và Attention Weights
# ==========================================

def extract_attention(module, x):

    b, c, h, w = x.shape

    n = h * w

    qkv = module.qkv(x)

    z = qkv.reshape(
        b,
        module.num_heads,
        -1,
        n
    )

    q, k, v = z.split(
        [
            module.key_dim,
            module.key_dim,
            module.head_dim
        ],
        dim=2
    )

    scores = (
        q * module.scale
    ).transpose(-2, -1) @ k

    weights = scores.softmax(dim=-1)

    context = (
        v @ weights.transpose(-2, -1)
    ).reshape(b, c, h, w)

    pe = module.pe(
        v.reshape(b, c, h, w)
    )

    return {

        "q": q,

        "k": k,

        "v": v,

        "scores": scores,

        "weights": weights,

        "context": context,

        "pe": pe
    }


# ==========================================
# 4. Tạo Forward Hook
# ==========================================

def create_hook(name, features):

    def hook(module, inputs, output):

        x = inputs[0].detach().clone()

        y = output.detach().clone()

        features[name] = {

            "input": x,

            "output": y
        }

    return hook


# ==========================================
# 5. Đăng ký hook cho Attention
# ==========================================

@torch.inference_mode()
def capture_attention(model, x):

    features = {}

    handles = []

    modules = {}

    for name, module in model.named_modules():

        if isinstance(module, OriginalAttention):

            modules[name] = module

            handle = module.register_forward_hook(
                create_hook(name, features)
            )

            handles.append(handle)

            print(
                "Registered Attention:",
                name
            )

    try:

        prediction = model(x)

    finally:

        for handle in handles:

            handle.remove()

    if not features:

        raise RuntimeError(
            "No Attention module captured"
        )

    return features, modules, prediction


# ==========================================
# 6. Thống kê tensor
# ==========================================

def print_statistics(name, tensor):

    print(f"\n{name}")

    print("-" * 45)

    print("Shape:", tuple(tensor.shape))

    print("Mean:", round(tensor.mean().item(), 6))

    print("Std:", round(tensor.std().item(), 6))

    print("Min:", round(tensor.min().item(), 6))

    print("Max:", round(tensor.max().item(), 6))


# ==========================================
# 7. Trực quan hóa Attention trên ảnh thật
# ==========================================

def visualize_real_attention(
    image_tensor,
    weights,
    h,
    w,
    name
):

    heads = weights.shape[1]

    center = (h // 2) * w + w // 2

    image = (
        image_tensor[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )

    fig, axes = plt.subplots(
        heads,
        3,
        figsize=(18, 6 * heads),
        squeeze=False,
        constrained_layout=True
    )

    fig.suptitle(
        f"Real Attention - {name}",
        fontsize=20,
        fontweight="bold"
    )

    vmax = weights[0, :, center].max().item()

    for head in range(heads):

        attention_map = weights[
            0, head, center
        ].reshape(h, w)

        # Phóng to từ 7x7 lên 224x224
        resized = torch.nn.functional.interpolate(
            attention_map.unsqueeze(0).unsqueeze(0),
            size=image.shape[:2],
            mode="bilinear",
            align_corners=False
        )[0, 0]

        # Ảnh đầu vào sau tiền xử lý
        axes[head, 0].imshow(image)

        axes[head, 0].set_title(
            "Model Input"
        )

        axes[head, 0].axis("off")

        # Attention Map
        im = axes[head, 1].imshow(
            attention_map.cpu().numpy(),
            cmap="hot",
            vmin=0,
            vmax=vmax
        )

        axes[head, 1].set_title(
            f"Head {head} - Query {center}"
        )

        axes[head, 1].axis("off")

        fig.colorbar(
            im,
            ax=axes[head, 1],
            shrink=0.8
        )

        # Chồng Attention Map lên ảnh
        axes[head, 2].imshow(image)

        axes[head, 2].imshow(
            resized.cpu().numpy(),
            cmap="jet",
            alpha=0.45,
            vmin=0,
            vmax=vmax
        )

        axes[head, 2].set_title(
            f"Head {head} - Attention Overlay"
        )

        axes[head, 2].axis("off")

    safe_name = name.replace(".", "_")

    path = OUTPUT_DIR / (
        f"01_attention_{safe_name}.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nSaved:", path.resolve())


# ==========================================
# 8. Vẽ Attention Matrix thực tế
# ==========================================

def visualize_matrix(weights, name):

    heads = weights.shape[1]

    fig, axes = plt.subplots(
        1,
        heads,
        figsize=(8 * heads, 7),
        squeeze=False,
        constrained_layout=True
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

    safe_name = name.replace(".", "_")

    path = OUTPUT_DIR / (
        f"02_matrix_{safe_name}.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path.resolve())


# ==========================================
# 9. MAIN
# ==========================================

@torch.inference_mode()
def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)

    print("INSPECT REAL YOLO11 ATTENTION")

    print("=" * 70)

    yolo = YOLO(str(MODEL_PATH))

    model = yolo.model.to(DEVICE).float().eval()

    x = load_image(IMAGE_PATH)

    print("Image:", IMAGE_PATH)

    print("Input shape:", tuple(x.shape))

    print("Classes:", yolo.names)

    features, modules, prediction = (
        capture_attention(model, x)
    )

    total_params = 0

    for name, data in features.items():

        module = modules[name]

        input_tensor = data["input"]

        output_tensor = data["output"]

        b, c, h, w = input_tensor.shape

        print("\n" + "=" * 70)

        print("ATTENTION MODULE:", name)

        print("=" * 70)

        params = count_parameters(module)

        total_params += params

        print("Dimension:", c)

        print("Number of heads:", module.num_heads)

        print("Head dimension:", module.head_dim)

        print("Key dimension:", module.key_dim)

        print("Scale:", module.scale)

        print("Total positions:", h * w)

        print("Parameters:", params)

        print(
            "QKV parameters:",
            count_parameters(module.qkv)
        )

        print(
            "PE parameters:",
            count_parameters(module.pe)
        )

        print(
            "Projection parameters:",
            count_parameters(module.proj)
        )

        info = extract_attention(
            module,
            input_tensor
        )

        print_statistics("Input", input_tensor)

        print_statistics("Query", info["q"])

        print_statistics("Key", info["k"])

        print_statistics("Value", info["v"])

        print_statistics(
            "Attention scores",
            info["scores"]
        )

        print_statistics(
            "Attention weights",
            info["weights"]
        )

        print_statistics(
            "Context",
            info["context"]
        )

        print_statistics(
            "Positional Encoding",
            info["pe"]
        )

        print_statistics(
            "Output",
            output_tensor
        )

        weights = info["weights"]

        center = (h // 2) * w + w // 2

        for head in range(module.num_heads):

            values = weights[0, head, center]

            print("\n" + "-" * 50)

            print(f"HEAD {head}")

            print("-" * 50)

            print("Center query:", center)

            print(
                "Attention sum:",
                values.sum().item()
            )

            print(
                "Maximum attention:",
                values.max().item()
            )

            index = values.argmax().item()

            print("Top index:", index)

            print("Top row:", index // w)

            print("Top column:", index % w)

            print("\nAttention map:")

            print(values.reshape(h, w))

        visualize_real_attention(
            x,
            weights,
            h,
            w,
            name
        )

        visualize_matrix(
            weights,
            name
        )

    print("\n" + "=" * 70)

    print("ATTENTION SUMMARY")

    print("=" * 70)

    print("Total Attention modules:", len(features))

    print("Total Attention parameters:", total_params)

    print(
        "Total model parameters:",
        count_parameters(model)
    )

    print(
        "Attention percentage:",
        f"{total_params / count_parameters(model) * 100:.2f}%"
    )

    print("\nINSPECTION COMPLETED")


if __name__ == "__main__":

    main()
