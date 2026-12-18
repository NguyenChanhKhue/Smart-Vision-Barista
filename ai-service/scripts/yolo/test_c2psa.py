import torch
import matplotlib.pyplot as plt
import csv
import math

from pathlib import Path

from ultralytics import YOLO

from ultralytics.nn.modules.block import (
    C2PSA as OriginalC2PSA
)

from c2psa import (
    C2PSA as ManualC2PSA,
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
    "runs/yolo_lab/c2psa"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. SO SÁNH TENSOR
# ==========================================

def compare_tensors(name, original, manual):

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

    print("\n" + "-" * 60)

    print(name)

    print("-" * 60)

    print("Shape:", tuple(original.shape))

    print("Max error:", max_error)

    print("Mean error:", mean_error)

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

        "exact_percentage": percentage,

        "status": "PASS" if passed else "FAIL"
    }


# ==========================================
# 3. TEST VỚI TRỌNG SỐ NGẪU NHIÊN
# ==========================================

@torch.inference_mode()
def test_c2psa():

    torch.manual_seed(42)

    configs = [

        {
            "c1": 256,
            "c2": 256,
            "n": 1,
            "e": 0.5
        },

        {
            "c1": 128,
            "c2": 128,
            "n": 1,
            "e": 0.5
        },

        {
            "c1": 256,
            "c2": 256,
            "n": 2,
            "e": 0.5
        },

        {
            "c1": 512,
            "c2": 512,
            "n": 1,
            "e": 0.5
        }
    ]

    print("\n" + "=" * 70)

    print("C2PSA RANDOM TEST")

    print("=" * 70)

    for index, config in enumerate(
        configs,
        start=1
    ):

        print(f"\nTEST CASE {index}")

        print("Config:", config)

        original = OriginalC2PSA(
            **config
        ).eval()

        manual = ManualC2PSA(
            **config
        ).eval()

        # Sao chép trọng số
        manual.load_state_dict(
            original.state_dict(),
            strict=True
        )

        x = torch.randn(
            1,
            config["c1"],
            7,
            7
        )

        original_output = original(x)

        manual_output = manual(x)

        original_params = count_parameters(
            original
        )

        manual_params = count_parameters(
            manual
        )

        print("Original params:", original_params)

        print("Manual params:", manual_params)

        assert original_params == manual_params

        assert manual_output.shape == x.shape

        result = compare_tensors(
            "Final Output",
            original_output,
            manual_output
        )

        assert result["status"] == "PASS"

        torch.testing.assert_close(
            manual_output,
            manual.stages(x)["Output"]
        )

    print("\nALL RANDOM TESTS PASSED")


# ==========================================
# 4. FORWARD HOOK
# ==========================================

def create_hook(name, features):

    def hook(module, inputs, output):

        features[name] = {

            "input": inputs[0].detach().clone(),

            "output": output.detach().clone()
        }

    return hook


# ==========================================
# 5. LẤY C2PSA TRONG BEST.PT
# ==========================================

@torch.inference_mode()
def capture_c2psa(model, x):

    modules = {}

    features = {}

    handles = []

    for name, module in model.named_modules():

        if isinstance(module, OriginalC2PSA):

            modules[name] = module

            handle = module.register_forward_hook(
                create_hook(name, features)
            )

            handles.append(handle)

            print("Registered C2PSA:", name)

    try:

        model(x)

    finally:

        for handle in handles:

            handle.remove()

    if not features:

        raise RuntimeError(
            "No C2PSA module found"
        )

    return modules, features


# ==========================================
# 6. LẤY TENSOR TRUNG GIAN CỦA BẢN GỐC
# ==========================================

def original_stages(module, x):

    maps = {}

    maps["Input"] = x

    x = module.cv1(x)

    maps["CV1"] = x

    a, b = x.split(
        (module.c, module.c),
        dim=1
    )

    maps["Branch A"] = a

    maps["Branch B"] = b

    for i, block in enumerate(
        module.m,
        start=1
    ):

        b = block(b)

        maps[f"PSABlock {i}"] = b

    merged = torch.cat(
        (a, b),
        dim=1
    )

    maps["Concat"] = merged

    maps["Output"] = module.cv2(merged)

    return maps


# ==========================================
# 7. TRỰC QUAN HÓA C2PSA
# ==========================================

def visualize_c2psa(stages, name):

    columns = 4

    rows = math.ceil(
        len(stages) / columns
    )

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(20, 5 * rows),
        squeeze=False,
        constrained_layout=True
    )

    fig.suptitle(
        f"C2PSA Feature Maps - {name}",
        fontsize=20,
        fontweight="bold"
    )

    for ax in axes.flat:

        ax.axis("off")

    for ax, (stage_name, tensor) in zip(
        axes.flat,
        stages.items()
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
            f"{stage_name}\n"
            f"{tuple(tensor.shape)}"
        )

        fig.colorbar(
            im,
            ax=ax,
            shrink=0.75
        )

        print(f"\n{stage_name}")

        print("Shape:", tuple(tensor.shape))

        print("Mean:", tensor.mean().item())

        print("Std:", tensor.std().item())

        print("Min:", tensor.min().item())

        print("Max:", tensor.max().item())

    safe_name = name.replace(".", "_")

    path = OUTPUT_DIR / (
        f"01_c2psa_{safe_name}.png"
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nSaved:", path.resolve())


# ==========================================
# 8. INSPECT VÀ PARITY
# ==========================================

@torch.inference_mode()
def inspect_and_parity():

    print("\n" + "=" * 70)

    print("INSPECT C2PSA WITH BEST.PT")

    print("=" * 70)

    yolo = YOLO(MODEL_PATH)

    model = yolo.model.to(
        DEVICE
    ).float().eval()

    x = load_image(IMAGE_PATH)

    print("Model:", MODEL_PATH)

    print("Image:", IMAGE_PATH)

    print("Input shape:", tuple(x.shape))

    modules, features = capture_c2psa(
        model,
        x
    )

    results = []

    total_params = 0

    for name, data in features.items():

        original = modules[name]

        input_tensor = data["input"]

        original_output = data["output"]

        # Lấy cấu hình thực tế
        c1 = original.cv1.conv.in_channels

        c2 = original.cv2.conv.out_channels

        hidden = original.c

        n = len(original.m)

        e = hidden / c1

        print("\n" + "=" * 70)

        print("C2PSA MODULE:", name)

        print("=" * 70)

        print("Input channels:", c1)

        print("Output channels:", c2)

        print("Hidden channels:", hidden)

        print("Number of PSABlocks:", n)

        print("Expansion:", e)

        print(
            "CV1 parameters:",
            count_parameters(original.cv1)
        )

        print(
            "PSABlock parameters:",
            count_parameters(original.m)
        )

        print(
            "CV2 parameters:",
            count_parameters(original.cv2)
        )

        params = count_parameters(original)

        total_params += params

        print("Total parameters:", params)

        # Khởi tạo bản tự viết
        manual = ManualC2PSA(
            c1=c1,
            c2=c2,
            n=n,
            e=e
        ).to(DEVICE).eval()

        if count_parameters(manual) != params:

            raise ValueError(
                "Parameter mismatch"
            )

        # Sao chép trọng số thực tế
        manual.load_state_dict(
            original.state_dict(),
            strict=True
        )

        print("\nWeights copied successfully")

        # Forward
        manual_output = manual(
            input_tensor
        )

        # Lấy tensor trung gian
        ref_maps = original_stages(
            original,
            input_tensor
        )

        manual_maps = manual.stages(
            input_tensor
        )

        # Trực quan hóa
        visualize_c2psa(
            manual_maps,
            name
        )

        # So sánh từng giai đoạn
        for stage_name in ref_maps:

            if stage_name in ["Input", "Output"]:

                continue

            result = compare_tensors(

                stage_name,

                ref_maps[stage_name],

                manual_maps[stage_name]
            )

            result["module"] = name

            results.append(result)

        # So sánh output từ Forward Hook
        result = compare_tensors(

            "Final Output",

            original_output,

            manual_output
        )

        result["module"] = name

        results.append(result)

        # Kiểm tra hàm stages
        result = compare_tensors(

            "Forward consistency",

            manual_output,

            manual_maps["Output"]
        )

        result["module"] = name

        results.append(result)

    print("\n" + "=" * 70)

    print("C2PSA ARCHITECTURE SUMMARY")

    print("=" * 70)

    print("Total C2PSA modules:", len(features))

    print("Total C2PSA parameters:", total_params)

    print(
        "Total model parameters:",
        count_parameters(model)
    )

    print(
        "C2PSA percentage:",
        f"{total_params / count_parameters(model) * 100:.2f}%"
    )

    return results


# ==========================================
# 9. LƯU CSV
# ==========================================

def save_csv(results):

    path = OUTPUT_DIR / "parity_c2psa.csv"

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
# 10. TỔNG KẾT
# ==========================================

def print_summary(results):

    print("\n" + "=" * 85)

    print("C2PSA PARITY SUMMARY")

    print("=" * 85)

    print(
        f"{'Component':<25}"
        f"{'Max Error':<20}"
        f"{'Mean Error':<20}"
        f"{'Status':<10}"
    )

    print("-" * 85)

    for row in results:

        print(
            f"{row['component']:<25}"
            f"{row['max_error']:<20.8e}"
            f"{row['mean_error']:<20.8e}"
            f"{row['status']:<10}"
        )

    passed = sum(
        row["status"] == "PASS"
        for row in results
    )

    total = len(results)

    print("\nTotal checks:", total)

    print("Passed:", passed)

    print("Failed:", total - passed)

    print(
        "Pass rate:",
        f"{passed / total * 100:.2f}%"
    )

    if passed == total:

        print("\nALL C2PSA TESTS PASSED")

    else:

        raise AssertionError(
            "C2PSA parity failed"
        )


# ==========================================
# 11. MAIN
# ==========================================

if __name__ == "__main__":

    # Test ngẫu nhiên
    test_c2psa()

    # Inspect + Visualize + Parity
    results = inspect_and_parity()

    # Lưu kết quả
    save_csv(results)

    # Tổng kết
    print_summary(results)