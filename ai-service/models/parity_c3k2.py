import torch
import csv

from pathlib import Path
from PIL import Image
from torchvision import transforms

from ultralytics import YOLO

# C3k2 gốc của Ultralytics
from ultralytics.nn.modules.block import (
    C3k2 as OriginalC3k2,
    C3k as OriginalC3k
)

# C3k2 do chúng ta tự viết
from c3k2 import C3k2 as ManualC3k2


# ==========================================
# 1. CẤU HÌNH
# ==========================================
AI_DIR = Path(__file__).resolve().parents[1]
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
    "runs/yolo_lab/parity_c3k2"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Ngưỡng sai số cho phép
ATOL = 1e-6
RTOL = 1e-5


# ==========================================
# 2. TÍNH TỔNG SỐ THAM SỐ
# ==========================================

def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


# ==========================================
# 3. TIỀN XỬ LÝ ẢNH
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

    # Chuyển ảnh thành tensor
    x = transform(image)

    # Thêm chiều batch
    x = x.unsqueeze(0)

    return x.to(DEVICE)


# ==========================================
# 4. LƯU INPUT VÀ OUTPUT TỪNG LAYER
# ==========================================

features = {}

handles = []


def create_hook(layer_index):

    def hook(module, inputs, output):

        # Lấy input thực tế
        input_tensor = (
            inputs[0]
            .detach()
            .clone()
        )

        # Lấy output thực tế
        output_tensor = (
            output
            .detach()
            .clone()
        )

        features[layer_index] = {

            "input": input_tensor,

            "output": output_tensor

        }

    return hook


# ==========================================
# 5. ĐĂNG KÝ FORWARD HOOK
# ==========================================

def register_hooks(model):

    print("\n" + "=" * 70)

    print("REGISTER FORWARD HOOKS")

    print("=" * 70)

    for index, layer in enumerate(model.model):

        if isinstance(layer, OriginalC3k2):

            handle = layer.register_forward_hook(
                create_hook(index)
            )

            handles.append(handle)

            print(
                f"Registered hook: Layer {index}"
            )


# ==========================================
# 6. GỠ FORWARD HOOK
# ==========================================

def remove_hooks():

    for handle in handles:

        handle.remove()

    handles.clear()


# ==========================================
# 7. ĐỌC CẤU HÌNH C3K2 GỐC
# ==========================================

def extract_config(layer):

    # Số channel đầu vào
    c1 = layer.cv1.conv.in_channels

    # Số channel đầu ra
    c2 = layer.cv2.conv.out_channels

    # Số channel ẩn
    hidden = layer.c

    # Số lượng block
    n = len(layer.m)

    # Expansion ratio
    e = hidden / c2

    # Kiểm tra block bên trong
    use_c3k = isinstance(
        layer.m[0],
        OriginalC3k
    )

    # Đọc Bottleneck bên trong
    if use_c3k:

        bottleneck = layer.m[0].m[0]

    else:

        bottleneck = layer.m[0]

    # Kiểm tra shortcut
    shortcut = bottleneck.add

    # Số groups
    groups = bottleneck.cv2.conv.groups

    config = {

        "c1": c1,

        "c2": c2,

        "n": n,

        "c3k": use_c3k,

        "e": e,

        "g": groups,

        "shortcut": shortcut

    }

    return config


# ==========================================
# 8. SO SÁNH TỪNG LAYER C3K2
# ==========================================

@torch.inference_mode()
def compare_layer(
    layer_index,
    original_layer,
    input_tensor,
    original_output
):

    print("\n" + "=" * 70)

    print(f"PARITY TEST - LAYER {layer_index}")

    print("=" * 70)

    # --------------------------------------
    # Bước 1: Lấy cấu hình thực tế
    # --------------------------------------

    config = extract_config(original_layer)

    print("\n--- CONFIGURATION ---")

    for key, value in config.items():

        print(f"{key}: {value}")

    # --------------------------------------
    # Bước 2: Khởi tạo C3k2 tự viết
    # --------------------------------------

    manual_layer = ManualC3k2(
        **config
    )

    manual_layer = manual_layer.to(DEVICE)

    manual_layer.eval()

    # --------------------------------------
    # Bước 3: So sánh số tham số
    # --------------------------------------

    original_params = count_parameters(
        original_layer
    )

    manual_params = count_parameters(
        manual_layer
    )

    print("\n--- PARAMETERS ---")

    print(
        "Original parameters:",
        original_params
    )

    print(
        "Manual parameters:",
        manual_params
    )

    params_match = (
        original_params == manual_params
    )

    print("Parameters match:", params_match)

    # --------------------------------------
    # Bước 4: Sao chép trọng số thật
    # --------------------------------------

    manual_layer.load_state_dict(
        original_layer.state_dict(),
        strict=True
    )

    print("\nWeights copied successfully")

    # --------------------------------------
    # Bước 5: Forward C3k2 tự viết
    # --------------------------------------

    manual_output = manual_layer(
        input_tensor
    )

    # --------------------------------------
    # Bước 6: So sánh kích thước
    # --------------------------------------

    print("\n--- TENSOR SHAPES ---")

    print(
        "Input shape:",
        tuple(input_tensor.shape)
    )

    print(
        "Original output:",
        tuple(original_output.shape)
    )

    print(
        "Manual output:",
        tuple(manual_output.shape)
    )

    shape_match = (
        original_output.shape
        == manual_output.shape
    )

    print("Shape match:", shape_match)

    if not shape_match:

        raise ValueError(
            f"Output shape mismatch at layer {layer_index}"
        )

    # --------------------------------------
    # Bước 7: Tính sai số
    # --------------------------------------

    difference = (
        original_output - manual_output
    ).abs()

    max_error = difference.max().item()

    mean_error = difference.mean().item()

    # Tổng số phần tử tensor
    total_elements = original_output.numel()

    # Số phần tử giống nhau tuyệt đối
    exact_elements = (
        original_output == manual_output
    ).sum().item()

    # Tỷ lệ giống nhau tuyệt đối
    exact_percentage = (
        exact_elements / total_elements
    ) * 100

    print("\n--- ERROR ANALYSIS ---")

    print("Max error:", max_error)

    print("Mean error:", mean_error)

    print("Total elements:", total_elements)

    print("Exact elements:", exact_elements)

    print(
        "Exact percentage:",
        f"{exact_percentage:.6f}%"
    )

    # --------------------------------------
    # Bước 8: So sánh Mean, Std, Min, Max
    # --------------------------------------

    print("\n--- STATISTICS ---")

    print(
        "Original mean:",
        original_output.mean().item()
    )

    print(
        "Manual mean:",
        manual_output.mean().item()
    )

    print(
        "Original std:",
        original_output.std().item()
    )

    print(
        "Manual std:",
        manual_output.std().item()
    )

    print(
        "Original min:",
        original_output.min().item()
    )

    print(
        "Manual min:",
        manual_output.min().item()
    )

    print(
        "Original max:",
        original_output.max().item()
    )

    print(
        "Manual max:",
        manual_output.max().item()
    )

    # --------------------------------------
    # Bước 9: Kiểm tra sai số cho phép
    # --------------------------------------

    values_match = torch.allclose(
        manual_output,
        original_output,
        atol=ATOL,
        rtol=RTOL
    )

    passed = (
        params_match
        and shape_match
        and values_match
    )

    status = "PASS" if passed else "FAIL"

    print("\nRESULT:", status)

    # --------------------------------------
    # Bước 10: Trả về kết quả
    # --------------------------------------

    return {

        "layer": layer_index,

        "c1": config["c1"],

        "c2": config["c2"],

        "n": config["n"],

        "c3k": config["c3k"],

        "e": config["e"],

        "original_params": original_params,

        "manual_params": manual_params,

        "max_error": max_error,

        "mean_error": mean_error,

        "total_elements": total_elements,

        "exact_elements": exact_elements,

        "exact_percentage": exact_percentage,

        "status": status

    }


# ==========================================
# 9. LƯU KẾT QUẢ RA FILE CSV
# ==========================================

def save_csv(results):

    save_path = (
        OUTPUT_DIR / "parity_c3k2.csv"
    )

    with open(
        save_path,
        mode="w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()

        writer.writerows(results)

    print("\nCSV saved:", save_path.resolve())


# ==========================================
# 10. TỔNG KẾT
# ==========================================

def print_summary(results):

    print("\n" + "=" * 85)

    print("C3K2 PARITY SUMMARY")

    print("=" * 85)

    print(
        f"{'Layer':<10}"
        f"{'C3k':<10}"
        f"{'Params':<15}"
        f"{'Max Error':<18}"
        f"{'Mean Error':<18}"
        f"{'Status':<10}"
    )

    print("-" * 85)

    for result in results:

        print(
            f"{result['layer']:<10}"
            f"{str(result['c3k']):<10}"
            f"{result['manual_params']:<15}"
            f"{result['max_error']:<18.8e}"
            f"{result['mean_error']:<18.8e}"
            f"{result['status']:<10}"
        )

    total_layers = len(results)

    passed = sum(
        result["status"] == "PASS"
        for result in results
    )

    total_params = sum(
        result["manual_params"]
        for result in results
    )

    total_elements = sum(
        result["total_elements"]
        for result in results
    )

    exact_elements = sum(
        result["exact_elements"]
        for result in results
    )

    print("\n" + "-" * 85)

    print("Total layers:", total_layers)

    print("Passed:", passed)

    print("Failed:", total_layers - passed)

    print("Total C3k2 parameters:", total_params)

    print("Total tensor elements:", total_elements)

    print("Exact tensor elements:", exact_elements)

    print(
        "Overall exact percentage:",
        f"{exact_elements / total_elements * 100:.6f}%"
    )

    expected_layers = {2, 4, 6, 8}

    tested_layers = {
        result["layer"]
        for result in results
    }

    success = (
        passed == total_layers
        and tested_layers == expected_layers
    )

    if success:

        print("\nALL C3K2 PARITY TESTS PASSED")

    else:

        print("\nCHECK FAILED OR MISSING LAYERS")

        print(
            "Missing layers:",
            expected_layers - tested_layers
        )

    return success


# ==========================================
# 11. HÀM MAIN
# ==========================================

@torch.inference_mode()
def main():

    print("=" * 70)

    print("C3K2 PARITY WITH REAL TRAINED WEIGHTS")

    print("=" * 70)

    # Kiểm tra đường dẫn
    if not Path(MODEL_PATH).is_file():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not Path(IMAGE_PATH).is_file():

        raise FileNotFoundError(
            f"Image not found: {IMAGE_PATH}"
        )

    # --------------------------------------
    # Load mô hình đã huấn luyện
    # --------------------------------------

    yolo = YOLO(MODEL_PATH)

    if yolo.task != "classify":

        raise ValueError(
            "Expected a classification model"
        )

    model = yolo.model

    model = model.to(DEVICE).float()

    model.eval()

    print("\nModel loaded successfully")

    print("Classes:", yolo.names)

    print(
        "Total model parameters:",
        count_parameters(model)
    )

    # --------------------------------------
    # Load ảnh thực tế
    # --------------------------------------

    x = load_image(IMAGE_PATH)

    print("\nImage loaded successfully")

    print("Image path:", IMAGE_PATH)

    print("Image tensor:", tuple(x.shape))

    # --------------------------------------
    # Đăng ký hook
    # --------------------------------------

    features.clear()

    register_hooks(model)

    # --------------------------------------
    # Forward toàn bộ mô hình gốc
    # --------------------------------------

    try:

        model(x)

    finally:

        remove_hooks()

    if not features:

        raise RuntimeError(
            "No C3k2 layers captured"
        )

    print(
        "\nCaptured layers:",
        list(features.keys())
    )

    # --------------------------------------
    # So sánh từng layer
    # --------------------------------------

    results = []

    for index, data in features.items():

        original_layer = model.model[index]

        input_tensor = data["input"]

        original_output = data["output"]

        result = compare_layer(
            layer_index=index,
            original_layer=original_layer,
            input_tensor=input_tensor,
            original_output=original_output
        )

        results.append(result)

    # --------------------------------------
    # In tổng kết và lưu CSV
    # --------------------------------------

    success = print_summary(results)

    save_csv(results)

    print("\nPARITY TEST COMPLETED")

    if not success:

        raise SystemExit(1)


if __name__ == "__main__":

    main()