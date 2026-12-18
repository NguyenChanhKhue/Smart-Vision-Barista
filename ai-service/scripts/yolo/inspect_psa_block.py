import torch

from ultralytics import YOLO

from ultralytics.nn.modules.block import (
    PSABlock as OriginalPSABlock
)

from inspect_attention import (
    MODEL_PATH,
    IMAGE_PATH,
    DEVICE,
    load_image,
    count_parameters
)


# ==========================================
# 1. Tạo Forward Hook
# ==========================================

def create_hook(name, features):

    def hook(module, inputs, output):

        features[name] = {

            "input": inputs[0].detach().clone(),

            "output": output.detach().clone()
        }

    return hook


# ==========================================
# 2. Lấy PSABlock thực tế
# ==========================================

@torch.inference_mode()
def capture_psa_block(model, x):

    features = {}

    modules = {}

    handles = []

    for name, module in model.named_modules():

        if isinstance(module, OriginalPSABlock):

            modules[name] = module

            handle = module.register_forward_hook(
                create_hook(name, features)
            )

            handles.append(handle)

            print(
                "Registered PSABlock:",
                name
            )

    try:

        model(x)

    finally:

        for handle in handles:

            handle.remove()

    if not features:

        raise RuntimeError(
            "No PSABlock captured"
        )

    return features, modules


# ==========================================
# 3. Đọc cấu hình PSABlock
# ==========================================

def extract_config(module):

    attention = module.attn

    c = (
        attention.head_dim
        * attention.num_heads
    )

    num_heads = attention.num_heads

    attn_ratio = (
        attention.key_dim
        / attention.head_dim
    )

    return {

        "c": c,

        "num_heads": num_heads,

        "attn_ratio": attn_ratio,

        "shortcut": module.add
    }


# ==========================================
# 4. Lấy tensor trung gian
# ==========================================

def extract_stages(module, x):

    attention = module.attn(x)

    after_attention = (
        x + attention
        if module.add
        else attention
    )

    hidden = module.ffn[0](
        after_attention
    )

    ffn = module.ffn[1](hidden)

    output = (
        after_attention + ffn
        if module.add
        else ffn
    )

    return {

        "Input": x,

        "Attention": attention,

        "After attention": after_attention,

        "FFN hidden": hidden,

        "FFN": ffn,

        "Output": output
    }


# ==========================================
# 5. Thống kê tensor
# ==========================================

def print_statistics(name, tensor):

    print(f"\n{name}")

    print("-" * 50)

    print("Shape:", tuple(tensor.shape))

    print("Mean:", round(tensor.mean().item(), 6))

    print("Std:", round(tensor.std().item(), 6))

    print("Min:", round(tensor.min().item(), 6))

    print("Max:", round(tensor.max().item(), 6))


# ==========================================
# 6. MAIN
# ==========================================

@torch.inference_mode()
def main():

    print("=" * 70)

    print("INSPECT REAL PSABLOCK")

    print("=" * 70)

    yolo = YOLO(MODEL_PATH)

    model = yolo.model.to(
        DEVICE
    ).float().eval()

    x = load_image(IMAGE_PATH)

    print("Model:", MODEL_PATH)

    print("Image:", IMAGE_PATH)

    print("Classes:", yolo.names)

    print("Input shape:", tuple(x.shape))

    features, modules = capture_psa_block(
        model,
        x
    )

    total_params = 0

    for name, data in features.items():

        module = modules[name]

        config = extract_config(module)

        input_tensor = data["input"]

        output_tensor = data["output"]

        print("\n" + "=" * 70)

        print("PSABLOCK:", name)

        print("=" * 70)

        print(module)

        print("\n--- CONFIGURATION ---")

        for key, value in config.items():

            print(f"{key}: {value}")

        params = count_parameters(module)

        total_params += params

        print("\n--- PARAMETERS ---")

        print(
            "Attention:",
            count_parameters(module.attn)
        )

        print(
            "FFN Conv 1:",
            count_parameters(module.ffn[0])
        )

        print(
            "FFN Conv 2:",
            count_parameters(module.ffn[1])
        )

        print(
            "FFN Total:",
            count_parameters(module.ffn)
        )

        print(
            "PSABlock Total:",
            params
        )

        stages = extract_stages(
            module,
            input_tensor
        )

        print("\n--- TENSOR STATISTICS ---")

        for stage_name, tensor in stages.items():

            print_statistics(
                stage_name,
                tensor
            )

        # Kiểm tra forward
        torch.testing.assert_close(
            stages["Output"],
            output_tensor,
            atol=1e-6,
            rtol=1e-5
        )

        print("\nForward reconstruction: PASS")

    model_params = count_parameters(model)

    print("\n" + "=" * 70)

    print("PSABLOCK SUMMARY")

    print("=" * 70)

    print("Total PSABlocks:", len(features))

    print("Total model parameters:", model_params)

    print("Total PSABlock parameters:", total_params)

    print(
        "PSABlock percentage:",
        f"{total_params / model_params * 100:.2f}%"
    )

    print("\nINSPECTION COMPLETED")


if __name__ == "__main__":

    main()