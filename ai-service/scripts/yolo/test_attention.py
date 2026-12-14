import torch

# Attention gốc của Ultralytics
from ultralytics.nn.modules.block import (
    Attention as OriginalAttention
)

# Attention do chúng ta tự viết
from attention import Attention as ManualAttention


# ==========================================
# 1. CẤU HÌNH SAI SỐ
# ==========================================

ATOL = 1e-6
RTOL = 1e-5


# ==========================================
# 2. TÍNH SỐ LƯỢNG THAM SỐ
# ==========================================

def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


# ==========================================
# 3. HÀM SO SÁNH HAI TENSOR
# ==========================================

def compare_tensors(name, original, manual):

    print(f"\n--- {name} ---")

    print(
        "Original shape:",
        tuple(original.shape)
    )

    print(
        "Manual shape:",
        tuple(manual.shape)
    )

    # Kiểm tra kích thước
    if original.shape != manual.shape:

        print("Shape mismatch")

        print("RESULT: FAIL")

        return False

    # Tính sai số tuyệt đối
    diff = (original - manual).abs()

    max_error = diff.max().item()

    mean_error = diff.mean().item()

    # Tổng số phần tử
    total_elements = original.numel()

    # Số phần tử giống nhau tuyệt đối
    exact_elements = (
        original == manual
    ).sum().item()

    # Tỷ lệ giống nhau
    exact_percentage = (
        exact_elements / total_elements
    ) * 100

    print("Max error:", max_error)

    print("Mean error:", mean_error)

    print("Total elements:", total_elements)

    print("Exact elements:", exact_elements)

    print(
        "Exact percentage:",
        f"{exact_percentage:.6f}%"
    )

    # Kiểm tra sai số cho phép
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
# 4. LẤY Q, K, V TỪ ATTENTION GỐC
# ==========================================

def extract_qkv(model, x):

    b, c, h, w = x.shape

    # Số vị trí không gian
    n = h * w

    # Tạo QKV
    qkv = model.qkv(x)

    # Reshape
    z = qkv.reshape(
        b,
        model.num_heads,
        -1,
        n
    )

    # Tách Query, Key, Value
    q, k, v = z.split(
        [
            model.key_dim,
            model.key_dim,
            model.head_dim
        ],
        dim=2
    )

    return qkv, q, k, v


# ==========================================
# 5. TÍNH ATTENTION WEIGHTS THAM CHIẾU
# ==========================================

def reference_attention_weights(
    model,
    q,
    k
):

    # Nhân ma trận Q transpose với K
    scores = torch.matmul(
        q.transpose(-2, -1),
        k
    )

    # Scale
    scores = scores * model.scale

    # Softmax
    weights = torch.softmax(
        scores,
        dim=-1
    )

    return weights


# ==========================================
# 6. KIỂM TRA SOFTMAX
# ==========================================

def check_softmax(weights):

    print("\n--- SOFTMAX CHECK ---")

    # Tổng từng hàng
    row_sums = weights.sum(dim=-1)

    print(
        "Minimum row sum:",
        row_sums.min().item()
    )

    print(
        "Maximum row sum:",
        row_sums.max().item()
    )

    print(
        "Minimum weight:",
        weights.min().item()
    )

    print(
        "Maximum weight:",
        weights.max().item()
    )

    # Kiểm tra tổng mỗi hàng xấp xỉ 1
    sum_check = torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        atol=ATOL,
        rtol=RTOL
    )

    # Kiểm tra trọng số không âm
    positive_check = bool(
        torch.all(weights >= 0)
    )

    # Kiểm tra trọng số không vượt quá 1
    range_check = bool(
        torch.all(weights <= 1)
    )

    # Kiểm tra NaN và Inf
    finite_check = bool(
        torch.isfinite(weights).all()
    )

    passed = (
        sum_check
        and positive_check
        and range_check
        and finite_check
    )

    print("Row sum check:", sum_check)

    print("Non-negative check:", positive_check)

    print("Range check:", range_check)

    print("Finite check:", finite_check)

    print(
        "RESULT:",
        "PASS" if passed else "FAIL"
    )

    return passed


# ==========================================
# 7. KIỂM THỬ MỘT CẤU HÌNH ATTENTION
# ==========================================

@torch.inference_mode()
def run_test_case(index, config):

    print("\n" + "=" * 75)

    print(f"TEST CASE {index}")

    print("=" * 75)

    dim = config["dim"]

    num_heads = config["num_heads"]

    attn_ratio = config["attn_ratio"]

    h = config["height"]

    w = config["width"]

    print("Dimension:", dim)

    print("Number of heads:", num_heads)

    print("Attention ratio:", attn_ratio)

    print("Height:", h)

    print("Width:", w)

    # ======================================
    # Bước 1: Khởi tạo Attention gốc
    # ======================================

    original = OriginalAttention(
        dim=dim,
        num_heads=num_heads,
        attn_ratio=attn_ratio
    ).eval()

    # ======================================
    # Bước 2: Khởi tạo Attention tự viết
    # ======================================

    manual = ManualAttention(
        dim=dim,
        num_heads=num_heads,
        attn_ratio=attn_ratio
    ).eval()

    # ======================================
    # Bước 3: Kiểm tra số tham số
    # ======================================

    original_params = count_parameters(
        original
    )

    manual_params = count_parameters(
        manual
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

    print(
        "QKV parameters:",
        count_parameters(manual.qkv)
    )

    print(
        "PE parameters:",
        count_parameters(manual.pe)
    )

    print(
        "Projection parameters:",
        count_parameters(manual.proj)
    )

    params_pass = (
        original_params == manual_params
    )

    print(
        "RESULT:",
        "PASS" if params_pass else "FAIL"
    )

    # ======================================
    # Bước 4: Sao chép trọng số
    # ======================================

    manual.load_state_dict(
        original.state_dict(),
        strict=True
    )

    print("\nWeights copied successfully")

    # ======================================
    # Bước 5: Tạo tensor đầu vào
    # ======================================

    x = torch.randn(
        1,
        dim,
        h,
        w
    )

    print("\nInput shape:", tuple(x.shape))

    # ======================================
    # Bước 6: Forward hai mô hình
    # ======================================

    original_output = original(x)

    manual_output, manual_weights = manual(
        x,
        return_weights=True
    )

    # ======================================
    # Bước 7: So sánh QKV
    # ======================================

    original_qkv, q1, k1, v1 = extract_qkv(
        original,
        x
    )

    manual_qkv, q2, k2, v2 = extract_qkv(
        manual,
        x
    )

    qkv_pass = compare_tensors(
        "QKV COMPARISON",
        original_qkv,
        manual_qkv
    )

    # ======================================
    # Bước 8: So sánh Query
    # ======================================

    query_pass = compare_tensors(
        "QUERY COMPARISON",
        q1,
        q2
    )

    # ======================================
    # Bước 9: So sánh Key
    # ======================================

    key_pass = compare_tensors(
        "KEY COMPARISON",
        k1,
        k2
    )

    # ======================================
    # Bước 10: So sánh Value
    # ======================================

    value_pass = compare_tensors(
        "VALUE COMPARISON",
        v1,
        v2
    )

    # ======================================
    # Bước 11: So sánh Attention Weights
    # ======================================

    ref_weights = reference_attention_weights(
        original,
        q1,
        k1
    )

    weights_pass = compare_tensors(
        "ATTENTION WEIGHTS COMPARISON",
        ref_weights,
        manual_weights
    )

    # ======================================
    # Bước 12: Kiểm tra Softmax
    # ======================================

    softmax_pass = check_softmax(
        manual_weights
    )

    # ======================================
    # Bước 13: So sánh Positional Encoding
    # ======================================

    original_pe = original.pe(
        v1.reshape(
            1,
            dim,
            h,
            w
        )
    )

    manual_pe = manual.pe(
        v2.reshape(
            1,
            dim,
            h,
            w
        )
    )

    pe_pass = compare_tensors(
        "POSITIONAL ENCODING",
        original_pe,
        manual_pe
    )

    # ======================================
    # Bước 14: So sánh Output cuối cùng
    # ======================================

    output_pass = compare_tensors(
        "FINAL OUTPUT COMPARISON",
        original_output,
        manual_output
    )

    # ======================================
    # Bước 15: Kiểm tra kích thước đầu ra
    # ======================================

    shape_pass = (
        manual_output.shape == x.shape
    )

    weights_shape_pass = (
        manual_weights.shape
        == (1, num_heads, h * w, h * w)
    )

    # ======================================
    # Bước 16: Tổng kết test case
    # ======================================

    checks = {

        "Parameters": params_pass,

        "QKV": qkv_pass,

        "Query": query_pass,

        "Key": key_pass,

        "Value": value_pass,

        "Attention weights": weights_pass,

        "Softmax": softmax_pass,

        "Positional Encoding": pe_pass,

        "Final Output": output_pass,

        "Output shape": shape_pass,

        "Attention shape": weights_shape_pass

    }

    print("\n" + "-" * 60)

    print(f"TEST CASE {index} SUMMARY")

    print("-" * 60)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(
            f"{name:<30} {status}"
        )

    all_passed = all(
        checks.values()
    )

    print("\n" + "-" * 60)

    print(
        "FINAL RESULT:",
        "PASS" if all_passed else "FAIL"
    )

    return all_passed


# ==========================================
# 8. CHẠY TOÀN BỘ TEST CASE
# ==========================================

def test_attention():

    torch.manual_seed(42)

    configs = [

        # Test case 1
        # Cấu hình tương ứng bài thực hành
        {
            "dim": 128,
            "num_heads": 2,
            "attn_ratio": 0.5,
            "height": 7,
            "width": 7
        },

        # Test case 2
        # Một Attention Head
        {
            "dim": 64,
            "num_heads": 1,
            "attn_ratio": 0.5,
            "height": 14,
            "width": 14
        },

        # Test case 3
        # Tăng số channel và số Head
        {
            "dim": 256,
            "num_heads": 4,
            "attn_ratio": 0.5,
            "height": 7,
            "width": 7
        },

        # Test case 4
        # Giữ nguyên channel, tăng số Head
        {
            "dim": 128,
            "num_heads": 4,
            "attn_ratio": 0.5,
            "height": 7,
            "width": 7
        },

        # Test case 5
        # Thay đổi Attention Ratio
        {
            "dim": 128,
            "num_heads": 2,
            "attn_ratio": 1.0,
            "height": 7,
            "width": 7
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

            print(
                f"\nTEST CASE {index} ERROR:"
            )

            print(type(error).__name__, error)

            passed = False

        results.append(passed)

    # ======================================
    # Tổng kết toàn bộ chương trình
    # ======================================

    print("\n" + "=" * 75)

    print("ATTENTION TEST SUMMARY")

    print("=" * 75)

    for index, passed in enumerate(
        results,
        start=1
    ):

        status = "PASS" if passed else "FAIL"

        print(
            f"Test case {index}: {status}"
        )

    total = len(results)

    passed_count = sum(results)

    failed_count = total - passed_count

    print("\nTotal test cases:", total)

    print("Passed:", passed_count)

    print("Failed:", failed_count)

    print(
        "Pass rate:",
        f"{passed_count / total * 100:.2f}%"
    )

    print("=" * 75)

    if failed_count == 0:

        print("ALL ATTENTION TESTS PASSED")

    else:

        raise AssertionError(
            f"{failed_count} attention test cases failed"
        )


# ==========================================
# 9. MAIN
# ==========================================

if __name__ == "__main__":

    test_attention()