import torch

# C3k2 gốc của Ultralytics
from ultralytics.nn.modules.block import C3k2 as OriginalC3k2

# C3k2 tự viết
from c3k2 import C3k2 as ManualC3k2


# ==========================================
# 1. Hàm tính tổng số tham số
# ==========================================
def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


# ==========================================
# 2. Hàm kiểm thử C3k2
# ==========================================
@torch.inference_mode()
def test_c3k2():

    # Cố định giá trị ngẫu nhiên
    torch.manual_seed(42)

    # Các trường hợp kiểm thử
    configs = [

        {
            "c1": 32,
            "c2": 64,
            "n": 1,
            "c3k": False,
            "e": 0.5
        },

        {
            "c1": 32,
            "c2": 64,
            "n": 2,
            "c3k": False,
            "e": 0.5
        },

        {
            "c1": 32,
            "c2": 64,
            "n": 1,
            "c3k": True,
            "e": 0.5
        },

        {
            "c1": 32,
            "c2": 64,
            "n": 2,
            "c3k": True,
            "e": 0.5
        }
    ]

    passed = 0

    # Duyệt từng test case
    for index, config in enumerate(configs, 1):

        print("\n" + "=" * 70)

        print(f"TEST CASE {index}")

        print("=" * 70)

        print("Configuration:", config)

        # ==================================
        # Bước 1: Khởi tạo mô hình gốc
        # ==================================
        original = OriginalC3k2(
            **config
        ).eval()

        # ==================================
        # Bước 2: Khởi tạo mô hình tự viết
        # ==================================
        manual = ManualC3k2(
            **config
        ).eval()

        # ==================================
        # Bước 3: Tính số lượng tham số
        # ==================================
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

        # ==================================
        # Bước 4: Sao chép trọng số
        # ==================================
        manual.load_state_dict(
            original.state_dict(),
            strict=True
        )

        print("\nWeights copied successfully")

        # ==================================
        # Bước 5: Tạo tensor đầu vào
        # ==================================
        x = torch.randn(
            1,
            config["c1"],
            56,
            56
        )

        # ==================================
        # Bước 6: Forward
        # ==================================
        y_original = original(x)

        y_manual = manual(x)

        print("\n--- TENSOR SHAPES ---")

        print(
            "Input shape:",
            tuple(x.shape)
        )

        print(
            "Original output:",
            tuple(y_original.shape)
        )

        print(
            "Manual output:",
            tuple(y_manual.shape)
        )

        # ==================================
        # Bước 7: Tính sai số
        # ==================================
        diff = (
            y_original - y_manual
        ).abs()

        max_error = diff.max().item()

        mean_error = diff.mean().item()

        print("\n--- ERROR ---")

        print("Max error:", max_error)

        print("Mean error:", mean_error)

        # ==================================
        # Bước 8: Thống kê tensor
        # ==================================
        print("\n--- STATISTICS ---")

        print(
            "Original mean:",
            y_original.mean().item()
        )

        print(
            "Manual mean:",
            y_manual.mean().item()
        )

        print(
            "Original std:",
            y_original.std().item()
        )

        print(
            "Manual std:",
            y_manual.std().item()
        )

        # ==================================
        # Bước 9: Kiểm tra kết quả
        # ==================================

        # Kiểm tra số tham số
        assert original_params == manual_params, (
            "Parameter mismatch"
        )

        # Kiểm tra kích thước
        assert y_original.shape == y_manual.shape, (
            "Shape mismatch"
        )

        # Kiểm tra shape mong đợi
        assert y_manual.shape == (
            1,
            config["c2"],
            56,
            56
        )

        # Kiểm tra từng giá trị tensor
        torch.testing.assert_close(
            y_original,
            y_manual,
            atol=1e-6,
            rtol=1e-5
        )

        passed += 1

        print("\nRESULT: PASS")

    # ======================================
    # Tổng kết
    # ======================================
    print("\n" + "=" * 70)

    print("TEST SUMMARY")

    print("=" * 70)

    print("Total test cases:", len(configs))

    print("Passed:", passed)

    print("Failed:", len(configs) - passed)

    print("ALL TEST CASES PASSED")


# ==========================================
# 3. Chạy chương trình
# ==========================================
if __name__ == "__main__":

    test_c3k2()