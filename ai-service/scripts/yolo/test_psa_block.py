import torch

from ultralytics.nn.modules.block import (
    PSABlock as OriginalPSABlock
)

from psa_block import PSABlock as ManualPSABlock


ATOL = 1e-6
RTOL = 1e-5


# ==========================================
# 1. Tính tổng tham số
# ==========================================

def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


# ==========================================
# 2. So sánh tensor
# ==========================================

def compare_tensors(name, original, manual):

    print(f"\n--- {name} ---")

    print("Original shape:", tuple(original.shape))

    print("Manual shape:", tuple(manual.shape))

    if original.shape != manual.shape:

        print("Shape mismatch")

        return False

    diff = (original - manual).abs()

    max_error = diff.max().item()

    mean_error = diff.mean().item()

    total = original.numel()

    exact = (
        original == manual
    ).sum().item()

    percentage = exact / total * 100

    print("Max error:", max_error)

    print("Mean error:", mean_error)

    print("Total elements:", total)

    print("Exact elements:", exact)

    print(
        "Exact percentage:",
        f"{percentage:.6f}%"
    )

    passed = torch.allclose(
        manual,
        original,
        atol=ATOL,
        rtol=RTOL
    )

    print(
        "RESULT:",
        "PASS" if passed else "FAIL"
    )

    return passed


# ==========================================
# 3. Chạy một test case
# ==========================================

@torch.inference_mode()
def run_test_case(index, config):

    print("\n" + "=" * 70)

    print(f"TEST CASE {index}")

    print("=" * 70)

    print("Configuration:", config)

    c = config["c"]

    h = config["height"]

    w = config["width"]

    kwargs = {

        "c": c,

        "num_heads": config["num_heads"],

        "attn_ratio": config["attn_ratio"],

        "shortcut": config["shortcut"]
    }

    # Khởi tạo mô hình gốc
    original = OriginalPSABlock(
        **kwargs
    ).eval()

    # Khởi tạo mô hình tự viết
    manual = ManualPSABlock(
        **kwargs
    ).eval()

    # Kiểm tra số tham số
    original_params = count_parameters(original)

    manual_params = count_parameters(manual)

    print("\nOriginal parameters:", original_params)

    print("Manual parameters:", manual_params)

    params_pass = original_params == manual_params

    # Sao chép trọng số
    manual.load_state_dict(
        original.state_dict(),
        strict=True
    )

    print("Weights copied successfully")

    # Tạo input
    x = torch.randn(2, c, h, w)

    print("Input shape:", tuple(x.shape))

    # Forward
    original_output = original(x)

    manual_output = manual(x)

    # Lấy tensor trung gian
    stages = manual.stages(x)

    # Attention gốc
    original_attn = original.attn(x)

    # Shortcut thứ nhất
    original_u = (
        x + original_attn
        if original.add
        else original_attn
    )

    # FFN
    original_hidden = original.ffn[0](
        original_u
    )

    original_ffn = original.ffn[1](
        original_hidden
    )

    # So sánh từng thành phần
    checks = {

        "Parameters": params_pass,

        "Attention": compare_tensors(
            "ATTENTION",
            original_attn,
            stages["Attention"]
        ),

        "Shortcut 1": compare_tensors(
            "SHORTCUT 1",
            original_u,
            stages["After attention"]
        ),

        "FFN Hidden": compare_tensors(
            "FFN HIDDEN",
            original_hidden,
            stages["FFN hidden"]
        ),

        "FFN": compare_tensors(
            "FFN OUTPUT",
            original_ffn,
            stages["FFN"]
        ),

        "Final Output": compare_tensors(
            "FINAL OUTPUT",
            original_output,
            manual_output
        ),

        "Forward consistency": compare_tensors(
            "FORWARD CONSISTENCY",
            manual_output,
            stages["Output"]
        ),

        "Output shape": (
            manual_output.shape == x.shape
        )
    }

    print("\n" + "-" * 60)

    print("TEST CASE SUMMARY")

    print("-" * 60)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{name:<30} {status}")

    return all(checks.values())


# ==========================================
# 4. Tổng hợp test case
# ==========================================

def test_psa_block():

    torch.manual_seed(42)

    configs = [

        {
            "c": 128,
            "num_heads": 2,
            "attn_ratio": 0.5,
            "shortcut": True,
            "height": 7,
            "width": 7
        },

        {
            "c": 128,
            "num_heads": 2,
            "attn_ratio": 0.5,
            "shortcut": False,
            "height": 7,
            "width": 7
        },

        {
            "c": 64,
            "num_heads": 1,
            "attn_ratio": 0.5,
            "shortcut": True,
            "height": 14,
            "width": 14
        },

        {
            "c": 128,
            "num_heads": 4,
            "attn_ratio": 1.0,
            "shortcut": True,
            "height": 5,
            "width": 9
        }
    ]

    results = []

    for index, config in enumerate(
        configs,
        start=1
    ):

        try:

            passed = run_test_case(
                index,
                config
            )

        except Exception as error:

            print(type(error).__name__, error)

            passed = False

        results.append(passed)

    print("\n" + "=" * 70)

    print("PSABLOCK TEST SUMMARY")

    print("=" * 70)

    for index, passed in enumerate(
        results,
        start=1
    ):

        status = "PASS" if passed else "FAIL"

        print(f"Test case {index}: {status}")

    print("\nTotal:", len(results))

    print("Passed:", sum(results))

    print("Failed:", len(results) - sum(results))

    if all(results):

        print("\nALL PSABLOCK TESTS PASSED")

    else:

        raise AssertionError(
            "PSABlock tests failed"
        )


if __name__ == "__main__":

    test_psa_block()