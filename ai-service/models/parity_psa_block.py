import torch
import csv

from pathlib import Path

from ultralytics import YOLO

from psa_block import (
    PSABlock as ManualPSABlock
)

from inspect_psa_block import (
    MODEL_PATH,
    IMAGE_PATH,
    DEVICE,
    load_image,
    count_parameters,
    capture_psa_block,
    extract_config,
    extract_stages
)


ATOL = 1e-6

RTOL = 1e-5

OUTPUT_DIR = Path(
    "runs/yolo_lab/parity_psa_block"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 1. So sánh tensor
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

    diff = (
        original - manual
    ).abs()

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
# 2. Kiểm chứng PSABlock
# ==========================================

@torch.inference_mode()
def parity_psa_block(
    name,
    original,
    input_tensor,
    original_output
):

    print("\n" + "=" * 70)

    print("PSABLOCK PARITY:", name)

    print("=" * 70)

    config = extract_config(original)

    print("\n--- CONFIGURATION ---")

    for key, value in config.items():

        print(f"{key}: {value}")

    # Khởi tạo PSABlock tự viết
    manual = ManualPSABlock(
        **config
    ).to(DEVICE).eval()

    original_params = count_parameters(
        original
    )

    manual_params = count_parameters(
        manual
    )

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

    # Forward mô hình tự viết
    manual_output = manual(
        input_tensor
    )

    # Lấy tensor trung gian
    original_stages = extract_stages(
        original,
        input_tensor
    )

    manual_stages = manual.stages(
        input_tensor
    )

    results = []

    # So sánh từng thành phần
    components = [

        "Attention",

        "After attention",

        "FFN hidden",

        "FFN"
    ]

    for component in components:

        result = compare_tensors(

            component,

            original_stages[component],

            manual_stages[component]
        )

        results.append(result)

    # So sánh output thật từ Forward Hook
    result = compare_tensors(

        "Final Output",

        original_output,

        manual_output
    )

    results.append(result)

    # Kiểm tra forward nội bộ
    result = compare_tensors(

        "Forward Consistency",

        manual_output,

        manual_stages["Output"]
    )

    results.append(result)

    for result in results:

        result["module"] = name

        result["parameters"] = manual_params

    return results


# ==========================================
# 3. Lưu kết quả CSV
# ==========================================

def save_csv(results):

    path = OUTPUT_DIR / "parity_psa_block.csv"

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

    print("PSABLOCK PARITY SUMMARY")

    print("=" * 90)

    print(
        f"{'Component':<30}"
        f"{'Max Error':<20}"
        f"{'Mean Error':<20}"
        f"{'Status':<10}"
    )

    print("-" * 90)

    for row in results:

        print(
            f"{row['component']:<30}"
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

    print("PSABLOCK PARITY WITH REAL WEIGHTS")

    print("=" * 70)

    yolo = YOLO(MODEL_PATH)

    model = yolo.model.to(
        DEVICE
    ).float().eval()

    x = load_image(IMAGE_PATH)

    print("Model:", MODEL_PATH)

    print("Image:", IMAGE_PATH)

    print("Input shape:", tuple(x.shape))

    features, modules = capture_psa_block(
        model,
        x
    )

    print(
        "PSABlock modules found:",
        len(features)
    )

    all_results = []

    for name, data in features.items():

        results = parity_psa_block(

            name,

            modules[name],

            data["input"],

            data["output"]
        )

        all_results.extend(results)

    success = print_summary(all_results)

    save_csv(all_results)

    if success:

        print("\nALL PSABLOCK PARITY TESTS PASSED")

    else:

        raise AssertionError(
            "PSABLOCK PARITY FAILED"
        )


if __name__ == "__main__":

    main()