import torch
import csv
import matplotlib.pyplot as plt

from pathlib import Path
from ultralytics import YOLO

from yolo11_manual import (
    YOLO11Manual,
    count_parameters
)

from inspect_attention import (
    MODEL_PATH,
    IMAGE_PATH,
    DEVICE,
    load_image
)


# ==========================================
# 1. CẤU HÌNH
# ==========================================

ATOL = 1e-6

RTOL = 1e-5

OUTPUT_DIR = Path(
    "runs/yolo_lab/yolo11_manual"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SAVE_PATH = OUTPUT_DIR / "yolo11_manual.pth"


# ==========================================
# 2. SO SÁNH TENSOR
# ==========================================

def compare_tensors(name, original, manual):

    if original.shape != manual.shape:

        raise ValueError(
            f"Shape mismatch: {name}"
        )

    diff = (original - manual).abs()

    max_error = diff.max().item()

    mean_error = diff.mean().item()

    total = original.numel()

    exact = (
        original == manual
    ).sum().item()

    percentage = exact / total * 100

    passed = torch.allclose(
        manual,
        original,
        atol=ATOL,
        rtol=RTOL
    )

    return {

        "component": name,

        "shape": str(tuple(original.shape)),

        "max_error": max_error,

        "mean_error": mean_error,

        "exact_percentage": percentage,

        "status": "PASS" if passed else "FAIL"
    }


# ==========================================
# 3. FORWARD HOOK MÔ HÌNH GỐC
# ==========================================

@torch.inference_mode()
def original_forward(model, x):

    features = {}

    handles = []

    def create_hook(name):

        def hook(module, inputs, output):

            features[name] = (
                output.detach().clone()
            )

        return hook

    # Forward Hook Backbone
    for index in range(10):

        layer = model.model[index]

        handle = layer.register_forward_hook(
            create_hook(f"Layer {index}")
        )

        handles.append(handle)

    # Forward Hook Classification Head
    head = model.model[10]

    components = {

        "Head Conv": head.conv,

        "Global Average Pooling": head.pool,

        "Dropout": head.drop,

        "Logits": head.linear
    }

    for name, module in components.items():

        handle = module.register_forward_hook(
            create_hook(name)
        )

        handles.append(handle)

    try:

        output = model(x)

    finally:

        for handle in handles:

            handle.remove()

    features["Flatten"] = features[
        "Global Average Pooling"
    ].flatten(1)

    # Lấy xác suất đầu ra thật
    if isinstance(output, (tuple, list)):

        probabilities = output[0]

    else:

        probabilities = output

    features["Softmax"] = probabilities

    # Xác nhận xác suất khớp với logits
    torch.testing.assert_close(
        probabilities,
        torch.softmax(features["Logits"], dim=1),
        atol=ATOL,
        rtol=RTOL
    )

    return features


# ==========================================
# 4. SO SÁNH DỰ ĐOÁN
# ==========================================

def print_prediction(
    names,
    original_probs,
    manual_probs
):

    print("\n" + "=" * 80)

    print("PREDICTION COMPARISON")

    print("=" * 80)

    print(
        f"{'Class':<20}"
        f"{'Original (%)':<20}"
        f"{'Manual (%)':<20}"
        f"{'Difference':<20}"
    )

    for i in range(len(names)):

        original = original_probs[0, i].item()

        manual = manual_probs[0, i].item()

        difference = abs(original - manual)

        print(
            f"{names[i]:<20}"
            f"{original * 100:<20.6f}"
            f"{manual * 100:<20.6f}"
            f"{difference:<20.8e}"
        )

    original_id = original_probs.argmax(
        dim=1
    ).item()

    manual_id = manual_probs.argmax(
        dim=1
    ).item()

    print("\nOriginal class:", names[original_id])

    print("Manual class:", names[manual_id])

    print("Same class:", original_id == manual_id)

    print(
        "Confidence:",
        f"{manual_probs.max().item() * 100:.2f}%"
    )

    return original_id == manual_id


# ==========================================
# 5. TRỰC QUAN HÓA CLASSIFICATION HEAD
# ==========================================

def visualize_head(x, stages, names):

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 11),
        constrained_layout=True
    )

    fig.suptitle(
        "YOLO11 Manual Classification Head",
        fontsize=20,
        fontweight="bold"
    )

    # Ảnh đầu vào
    image = (
        x[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )

    axes[0, 0].imshow(image)

    axes[0, 0].set_title("Input Image")

    axes[0, 0].axis("off")

    # Backbone output
    feature = (
        stages["Layer 9"][0]
        .abs()
        .mean(dim=0)
        .cpu()
        .numpy()
    )

    im1 = axes[0, 1].imshow(
        feature,
        cmap="viridis"
    )

    axes[0, 1].set_title(
        "Backbone Output - 256x7x7"
    )

    fig.colorbar(im1, ax=axes[0, 1])

    # Head Conv
    feature = (
        stages["Head Conv"][0]
        .abs()
        .mean(dim=0)
        .cpu()
        .numpy()
    )

    im2 = axes[0, 2].imshow(
        feature,
        cmap="viridis"
    )

    axes[0, 2].set_title(
        "Head Conv - 1280x7x7"
    )

    fig.colorbar(im2, ax=axes[0, 2])

    # Flatten vector
    vector = stages[
        "Flatten"
    ][0].cpu().numpy()

    axes[1, 0].plot(
        vector,
        linewidth=0.8
    )

    axes[1, 0].set_title(
        "1280 Features after Pooling"
    )

    axes[1, 0].set_xlabel("Feature index")

    axes[1, 0].set_ylabel("Value")

    # Tên lớp
    labels = [
        names[i]
        for i in range(len(names))
    ]

    # Logits
    logits = stages[
        "Logits"
    ][0].cpu().numpy()

    axes[1, 1].bar(
        labels,
        logits,
        color="#4C78A8"
    )

    axes[1, 1].set_title("Logits")

    axes[1, 1].axhline(
        0,
        color="black",
        linewidth=0.8
    )

    # Softmax
    probabilities = stages[
        "Softmax"
    ][0].cpu().numpy()

    bars = axes[1, 2].bar(
        labels,
        probabilities * 100,
        color="#59A14F"
    )

    axes[1, 2].set_ylim(0, 110)

    axes[1, 2].set_title(
        "Softmax Probabilities"
    )

    for bar, probability in zip(
        bars,
        probabilities
    ):

        axes[1, 2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{probability * 100:.2f}%",
            ha="center"
        )

    path = OUTPUT_DIR / "01_classification_head.png"

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nImage saved:", path.resolve())


# ==========================================
# 6. LƯU KẾT QUẢ CSV
# ==========================================

def save_csv(results):

    path = OUTPUT_DIR / "manual_parity.csv"

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()

        writer.writerows(results)

    print("CSV saved:", path.resolve())


# ==========================================
# 7. TỔNG KẾT
# ==========================================

def print_summary(results):

    print("\n" + "=" * 100)

    print("YOLO11 MANUAL PARITY SUMMARY")

    print("=" * 100)

    print(
        f"{'Component':<30}"
        f"{'Max Error':<20}"
        f"{'Mean Error':<20}"
        f"{'Exact %':<15}"
        f"{'Status':<10}"
    )

    print("-" * 100)

    for row in results:

        print(
            f"{row['component']:<30}"
            f"{row['max_error']:<20.8e}"
            f"{row['mean_error']:<20.8e}"
            f"{row['exact_percentage']:<15.6f}"
            f"{row['status']:<10}"
        )

    passed = sum(
        row["status"] == "PASS"
        for row in results
    )

    print("\nTotal checks:", len(results))

    print("Passed:", passed)

    print("Failed:", len(results) - passed)

    print(
        "Pass rate:",
        f"{passed / len(results) * 100:.2f}%"
    )

    return passed == len(results)


# ==========================================
# 8. MAIN
# ==========================================

@torch.inference_mode()
def main():

    print("=" * 75)

    print("YOLO11 MANUAL FULL MODEL PARITY")

    print("=" * 75)

    # Load best.pt
    yolo = YOLO(MODEL_PATH)

    if yolo.task != "classify":

        raise ValueError(
            "Expected classification model"
        )

    original = (
        yolo.model
        .to(DEVICE)
        .float()
        .eval()
    )

    if len(original.model) != 11:

        raise ValueError(
            "Expected 10 backbone layers and 1 head"
        )

    names = yolo.names

    num_classes = len(names)

    print("Classes:", names)

    print("Number of classes:", num_classes)

    # Khởi tạo YOLO11 Manual
    manual = YOLO11Manual(
        num_classes=num_classes
    ).to(DEVICE).eval()

    # Sao chép trọng số
    manual.load_from_yolo(original)

    # So sánh số lượng tham số
    original_params = count_parameters(original)

    manual_params = count_parameters(manual)

    print("\n" + "=" * 75)

    print("MODEL PARAMETERS")

    print("=" * 75)

    print("Original:", original_params)

    print("Manual:", manual_params)

    print(
        "Backbone:",
        count_parameters(manual.backbone)
    )

    print(
        "Classification Head:",
        count_parameters(manual.head)
    )

    if original_params != manual_params:

        raise ValueError("Parameter mismatch")

    # Đọc ảnh
    x = load_image(IMAGE_PATH)

    print("\nImage:", IMAGE_PATH)

    print("Input shape:", tuple(x.shape))

    # Forward mô hình gốc
    original_maps = original_forward(
        original,
        x
    )

    # Forward mô hình tự viết
    manual_maps = manual.stages(x)

    manual_logits = manual(x)

    manual_probs = manual.predict_proba(x)

    results = []

    # So sánh 10 layer Backbone
    for index in range(10):

        name = f"Layer {index}"

        results.append(
            compare_tensors(
                name,
                original_maps[name],
                manual_maps[name]
            )
        )

    # So sánh Classification Head
    head_components = [

        "Head Conv",

        "Global Average Pooling",

        "Flatten",

        "Dropout",

        "Logits",

        "Softmax"
    ]

    for name in head_components:

        results.append(
            compare_tensors(
                name,
                original_maps[name],
                manual_maps[name]
            )
        )

    # Kiểm tra forward hoàn chỉnh
    results.append(
        compare_tensors(
            "Full Forward Logits",
            original_maps["Logits"],
            manual_logits
        )
    )

    results.append(
        compare_tensors(
            "Full Forward Softmax",
            original_maps["Softmax"],
            manual_probs
        )
    )

    # Hiển thị dự đoán
    same_class = print_prediction(
        names,
        original_maps["Softmax"],
        manual_probs
    )

    # In tổng kết
    success = print_summary(results)

    # Lưu CSV và ảnh
    save_csv(results)

    visualize_head(
        x,
        manual_maps,
        names
    )

    if not success or not same_class:

        raise AssertionError(
            "YOLO11 Manual parity failed"
        )

    # Lưu mô hình tự viết
    manual.save_manual(SAVE_PATH)

    # Load lại mô hình đã lưu
    restored = YOLO11Manual.load_manual(
        SAVE_PATH,
        device=DEVICE
    )

    restored_logits = restored(x)

    restored_probs = restored.predict_proba(x)

    # Kiểm tra sau khi load lại
    torch.testing.assert_close(
        restored_logits,
        manual_logits,
        atol=ATOL,
        rtol=RTOL
    )

    torch.testing.assert_close(
        restored_probs,
        manual_probs,
        atol=ATOL,
        rtol=RTOL
    )

    print("\n" + "=" * 75)

    print("SAVE AND RELOAD CHECK: PASS")

    print("ALL YOLO11 MANUAL TESTS PASSED")

    print("=" * 75)

    print("\nFinal model:", SAVE_PATH.resolve())


if __name__ == "__main__":

    main()