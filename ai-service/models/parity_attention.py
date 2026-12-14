import torch
import csv

from pathlib import Path
from ultralytics import YOLO

# Attention tự viết
from attention import Attention as ManualAttention

# Tái sử dụng các hàm từ inspect_attention.py
from inspect_attention import (
    MODEL_PATH,
    IMAGE_PATH,
    DEVICE,
    load_image,
    count_parameters,
    capture_attention,
    extract_attention
)


# ==========================================
# CẤU HÌNH
# ==========================================

ATOL = 1e-6

RTOL = 1e-5

OUTPUT_DIR = Path(
    "runs/yolo_lab/parity_attention"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 1. So sánh hai tensor
# ==========================================

def compare_tensors(name, original, manual):

    print("\n" + "-" * 60)

    print(name)

    print("-" * 60)

    print(
        "Original shape:",
        tuple(original.shape)
    )

    print(
        "Manual shape:",
        tuple(manual.shape)
    )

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

    print("Max error:", max_error)

    print("Mean error:", mean_error)

    print("Total elements:", total)

    print("Exact elements:", exact)

    print(
        "Exact percentage:",
        f"{percentage:.6f}%"
    )

    print(
        "RESULT:",
        "PASS" if passed else "FAIL"
    )

    return {

        "component": name,

        "max_error": max_error,

        "mean_error": mean_error,

        "total_elements": total,

        "exact_elements": exact,

        "exact_percentage": percentage,

        "status": "PASS" if passed else "FAIL"
    }


# ==========================================
# 2. Kiểm chứng Attention
# ==========================================

@torch.inference_mode()
def parity_attention(
    name,
    original,
    input_tensor,
    original_output
):

    print("\n" + "=" * 70)

    print("ATTENTION PARITY:", name)

    print("=" * 70)

    # Đọc cấu hình từ module gốc
    dim = input_tensor.shape[1]

    num_heads = original.num_heads

    attn_ratio = (
        original.key_dim
        / original.head_dim
    )

    print("Dimension:", dim)

    print("Number of heads:", num_heads)

    print("Attention ratio:", attn_ratio)

    print("Key dimension:", original.key_dim)

    print("Head dimension:", original.head_dim)

    # Khởi tạo Attention tự viết
    manual = ManualAttention(
        dim=dim,
        num_heads=num_heads,
        attn_ratio=attn_ratio
    ).to(DEVICE).eval()

    # Tính tham số
    original_params = count_parameters(original)

    manual_params = count_parameters(manual)

    print("\nOriginal parameters:", original_params)

    print("Manual parameters:", manual_params)

    if original_params != manual_params:

        raise ValueError(
            "Parameter mismatch"
        )

    # Sao chép trọng số thật
    manual.load_state_dict(
        original.state_dict(),
        strict=True
    )

    print("\nWeights copied successfully")

    # Forward Attention tự viết
    manual_output, manual_weights = manual(
        input_tensor,
        return_weights=True
    )

    # Tính các tensor trung gian
    original_info = extract_attention(
        original,
        input_tensor
    )

    manual_info = extract_attention(
        manual,
        input_tensor
    )

    results = []

    # ======================================
    # So sánh Query, Key, Value
    # ======================================

    components = [

        ("Query", "q"),

        ("Key", "k"),

        ("Value", "v"),

        ("Attention Scores", "scores"),

        ("Attention Context", "context"),

        ("Positional Encoding", "pe")
    ]

    for label, key in components:

        result = compare_tensors(
            label,
            original_info[key],
            manual_info[key]
        )

        results.append(result)

    # ======================================
    # So sánh Attention Weights
    # ======================================

    result = compare_tensors(
        "Attention Weights",
        original_info["weights"],
        manual_weights
    )

    results.append(result)

    # ======================================
    # So sánh Output thực tế
    # ======================================

    result = compare_tensors(
        "Final Output",
        original_output,
        manual_output
    )

    results.append(result)

    # ======================================
    # Kiểm tra Softmax
    # ======================================

    row_sums = manual_weights.sum(dim=-1)

    result = compare_tensors(
        "Softmax Row Sum",
        torch.ones_like(row_sums),
        row_sums
    )

    results.append(result)

    # Thêm tên module
    for result in results:

        result["module"] = name

        result["parameters"] = manual_params

    return results


# ==========================================
# 3. Lưu CSV
# ==========================================

def save_csv(results):

    path = OUTPUT_DIR / "parity_attention.csv"

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()

        writer.writerows(results)

    print("\nCSV saved:", path.resolve())


# ==========================================
# 4. Tổng kết
# ==========================================

def print_summary(results):

    print("\n" + "=" * 90)

    print("ATTENTION PARITY SUMMARY")

    print("=" * 90)

    print(
        f"{'Component':<28}"
        f"{'Max Error':<20}"
        f"{'Mean Error':<20}"
        f"{'Status':<10}"
    )

    print("-" * 90)

    for row in results:

        print(
            f"{row['component']:<28}"
            f"{row['max_error']:<20.8e}"
            f"{row['mean_error']:<20.8e}"
            f"{row['status']:<10}"
        )

    passed = sum(
        row["status"] == "PASS"
        for row in results
    )

    total = len(results)

    print("\n" + "-" * 90)

    print("Total checks:", total)

    print("Passed:", passed)

    print("Failed:", total - passed)

    print(
        "Pass rate:",
        f"{passed / total * 100:.2f}%"
    )

    return passed == total


# ==========================================
# 5. MAIN
# ==========================================

@torch.inference_mode()
def main():

    print("=" * 70)

    print("ATTENTION PARITY WITH REAL WEIGHTS")

    print("=" * 70)

    # Load mô hình
    yolo = YOLO(MODEL_PATH)

    model = yolo.model.to(DEVICE).float().eval()

    # Load ảnh
    x = load_image(IMAGE_PATH)

    print("Model:", MODEL_PATH)

    print("Image:", IMAGE_PATH)

    print("Input shape:", tuple(x.shape))

    # Lấy Attention thực tế
    features, modules, _ = capture_attention(
        model,
        x
    )

    print(
        "Attention modules found:",
        len(features)
    )

    all_results = []

    for name, data in features.items():

        original = modules[name]

        results = parity_attention(
            name,
            original,
            data["input"],
            data["output"]
        )

        all_results.extend(results)

    success = print_summary(all_results)

    save_csv(all_results)

    if success:

        print("\nALL ATTENTION PARITY TESTS PASSED")

    else:

        raise AssertionError(
            "ATTENTION PARITY FAILED"
        )


if __name__ == "__main__":

    main()