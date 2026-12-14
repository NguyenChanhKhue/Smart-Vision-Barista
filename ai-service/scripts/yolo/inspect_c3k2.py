import torch
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

from ultralytics import YOLO
from ultralytics.nn.modules.block import C3k2, C3k


# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# ==========================================

AI_DIR = Path(__file__).resolve().parents[2]
ROOT = AI_DIR.parent

MODEL_PATH = (
    ROOT
    / "runs/classify/runs/vision"
    / "drinks_smoke/weights/best.pt"
)

IMAGE_PATH = AI_DIR / "samples/drink.png"

OUTPUT_DIR = Path(
    "runs/yolo_lab/inspect_c3k2"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. TÍNH SỐ LƯỢNG THAM SỐ
# ==========================================

def count_parameters(module):

    return sum(
        p.numel()
        for p in module.parameters()
    )


# ==========================================
# 3. LƯU FEATURE MAP
# ==========================================

features = {}

handles = []


def create_hook(layer_index):

    def hook(module, inputs, output):

        # Lấy tensor đầu vào
        x = inputs[0].detach().cpu().clone()

        # Lấy tensor đầu ra
        y = output.detach().cpu().clone()

        # Lưu dữ liệu
        features[layer_index] = {

            "input": x,

            "output": y
        }

    return hook


# ==========================================
# 4. PHÂN TÍCH KIẾN TRÚC C3K2
# ==========================================

def inspect_architecture(model):

    print("\n" + "=" * 70)

    print("C3K2 ARCHITECTURE")

    print("=" * 70)

    total_c3k2_params = 0

    total_layers = 0

    for index, layer in enumerate(
        model.model
    ):

        # Chỉ lấy layer C3k2
        if not isinstance(layer, C3k2):

            continue

        total_layers += 1

        # Số channel đầu vào
        c1 = layer.cv1.conv.in_channels

        # Số channel đầu ra
        c2 = layer.cv2.conv.out_channels

        # Hidden channel
        hidden = layer.c

        # Số block bên trong
        n = len(layer.m)

        # Loại block
        block_type = type(
            layer.m[0]
        ).__name__ if n else "None"

        # Kiểm tra có sử dụng C3k
        use_c3k = any(
            isinstance(block, C3k)
            for block in layer.m
        )

        # Tính số tham số
        params = count_parameters(layer)

        total_c3k2_params += params

        print("\n" + "-" * 70)

        print(f"LAYER {index} - C3k2")

        print("-" * 70)

        print("Input channels:", c1)

        print("Output channels:", c2)

        print("Hidden channels:", hidden)

        print("Number of blocks:", n)

        print("Block type:", block_type)

        print("Use C3k:", use_c3k)

        print("Parameters:", params)

        # Tham số từng thành phần
        print(
            "CV1 parameters:",
            count_parameters(layer.cv1)
        )

        for i, block in enumerate(layer.m):

            print(
                f"Block {i + 1} parameters:",
                count_parameters(block)
            )

        print(
            "CV2 parameters:",
            count_parameters(layer.cv2)
        )

        # Đăng ký forward hook
        handle = layer.register_forward_hook(
            create_hook(index)
        )

        handles.append(handle)

    total_params = count_parameters(model)

    print("\n" + "=" * 70)

    print("ARCHITECTURE SUMMARY")

    print("=" * 70)

    print("Total C3k2 layers:", total_layers)

    print("Total model parameters:", total_params)

    print(
        "Total C3k2 parameters:",
        total_c3k2_params
    )

    print(
        "C3k2 parameter percentage:",
        f"{total_c3k2_params / total_params * 100:.2f}%"
    )


# ==========================================
# 5. THỐNG KÊ FEATURE MAP
# ==========================================

def print_feature_statistics():

    print("\n" + "=" * 70)

    print("FEATURE MAP STATISTICS")

    print("=" * 70)

    for index, data in features.items():

        x = data["input"]

        y = data["output"]

        print("\n" + "-" * 60)

        print(f"LAYER {index} - C3k2")

        print("-" * 60)

        print("Input shape:", tuple(x.shape))

        print("Output shape:", tuple(y.shape))

        print(
            "Input mean:",
            round(x.mean().item(), 6)
        )

        print(
            "Output mean:",
            round(y.mean().item(), 6)
        )

        print(
            "Output std:",
            round(y.std().item(), 6)
        )

        print(
            "Output min:",
            round(y.min().item(), 6)
        )

        print(
            "Output max:",
            round(y.max().item(), 6)
        )


# ==========================================
# 6. CHUYỂN TENSOR THÀNH FEATURE MAP 2D
# ==========================================

def to_feature_map(tensor):

    feature = tensor[0]

    feature = feature.abs()

    feature = feature.mean(dim=0)

    return feature.numpy()


# ==========================================
# 7. VẼ INPUT VÀ OUTPUT TỪNG LAYER
# ==========================================

def visualize_features():

    number_layers = len(features)

    fig, axes = plt.subplots(
        number_layers,
        2,
        figsize=(14, 5 * number_layers),
        squeeze=False,
        constrained_layout=True
    )

    fig.suptitle(
        "YOLO11 - Real C3k2 Feature Maps",
        fontsize=20,
        fontweight="bold"
    )

    for row, (index, data) in enumerate(
        features.items()
    ):

        x = data["input"]

        y = data["output"]

        input_map = to_feature_map(x)

        output_map = to_feature_map(y)

        # Vẽ input
        im1 = axes[row, 0].imshow(
            input_map,
            cmap="viridis"
        )

        axes[row, 0].set_title(
            f"Layer {index} - Input\n"
            f"{tuple(x.shape)}"
        )

        axes[row, 0].axis("off")

        fig.colorbar(
            im1,
            ax=axes[row, 0],
            shrink=0.8
        )

        # Vẽ output
        im2 = axes[row, 1].imshow(
            output_map,
            cmap="viridis"
        )

        axes[row, 1].set_title(
            f"Layer {index} - Output\n"
            f"{tuple(y.shape)}"
        )

        axes[row, 1].axis("off")

        fig.colorbar(
            im2,
            ax=axes[row, 1],
            shrink=0.8
        )

    save_path = OUTPUT_DIR / "01_c3k2_layers.png"

    fig.savefig(
        save_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nSaved:", save_path.resolve())


# ==========================================
# 8. VẼ 16 CHANNEL CỦA TỪNG LAYER
# ==========================================

def visualize_channels():

    for index, data in features.items():

        output = data["output"][0]

        number_channels = min(
            16,
            output.shape[0]
        )

        fig, axes = plt.subplots(
            4,
            4,
            figsize=(14, 14),
            constrained_layout=True
        )

        fig.suptitle(
            f"Layer {index} - First 16 Channels",
            fontsize=18,
            fontweight="bold"
        )

        for ax in axes.flat:

            ax.axis("off")

        for i in range(number_channels):

            channel = output[i].numpy()

            ax = axes.flat[i]

            ax.imshow(
                channel,
                cmap="viridis"
            )

            ax.set_title(
                f"Channel {i}"
            )

        save_path = OUTPUT_DIR / (
            f"02_layer_{index}_channels.png"
        )

        fig.savefig(
            save_path,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Saved:", save_path.resolve())


# ==========================================
# 9. SO SÁNH ẢNH GỐC VÀ CÁC FEATURE MAP
# ==========================================

def visualize_progression():

    image = Image.open(
        IMAGE_PATH
    ).convert("RGB")

    number_images = len(features) + 1

    fig, axes = plt.subplots(
        1,
        number_images,
        figsize=(5 * number_images, 5),
        constrained_layout=True
    )

    fig.suptitle(
        "Feature Extraction Through YOLO11",
        fontsize=18,
        fontweight="bold"
    )

    # Ảnh gốc
    axes[0].imshow(image)

    axes[0].set_title("Original Image")

    axes[0].axis("off")

    # Các layer C3k2
    for i, (index, data) in enumerate(
        features.items(),
        start=1
    ):

        output = data["output"]

        feature = to_feature_map(output)

        axes[i].imshow(
            feature,
            cmap="viridis"
        )

        axes[i].set_title(
            f"Layer {index}\n"
            f"{tuple(output.shape)}"
        )

        axes[i].axis("off")

    save_path = OUTPUT_DIR / (
        "03_feature_progression.png"
    )

    fig.savefig(
        save_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", save_path.resolve())


# ==========================================
# 10. HÀM MAIN
# ==========================================

def main():

    print("=" * 70)

    print("LOAD YOLO11 MODEL")

    print("=" * 70)

    # Kiểm tra file
    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not IMAGE_PATH.is_file():

        raise FileNotFoundError(
            f"Image not found: {IMAGE_PATH}"
        )

    # Load mô hình
    yolo = YOLO(str(MODEL_PATH))

    model = yolo.model

    model.eval()

    print("Model loaded successfully")

    print("Task:", yolo.task)

    print("Classes:", yolo.names)

    if yolo.task != "classify":

        raise ValueError(
            "Expected a classification model"
        )

    # Phân tích kiến trúc
    inspect_architecture(model)

    # Chạy dự đoán
    try:

        results = yolo.predict(
            source=str(IMAGE_PATH),
            imgsz=224,
            device="cpu",
            verbose=False,
            save=False
        )

    finally:

        # Gỡ hook sau khi forward
        for handle in handles:

            handle.remove()

    if not features:

        raise RuntimeError(
            "No C3k2 feature maps captured"
        )

    # In kết quả dự đoán
    result = results[0]

    probs = result.probs

    print("\n" + "=" * 70)

    print("PREDICTION RESULT")

    print("=" * 70)

    print(
        "Predicted class:",
        result.names[probs.top1]
    )

    print(
        "Confidence:",
        f"{probs.top1conf.item() * 100:.2f}%"
    )

    # In xác suất từng lớp
    for i, probability in enumerate(
        probs.data.cpu().tolist()
    ):

        print(
            f"{result.names[i]}: "
            f"{probability * 100:.2f}%"
        )

    # Thống kê tensor
    print_feature_statistics()

    # Vẽ feature map
    visualize_features()

    # Vẽ từng channel
    visualize_channels()

    # Vẽ quá trình trích xuất đặc trưng
    visualize_progression()

    print("\n" + "=" * 70)

    print("INSPECTION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":

    main()
