import torch
import torch.nn as nn

from backbone import (
    YOLO11Backbone,
    Conv,
    count_parameters
)


# ==========================================
# 1. CLASSIFICATION HEAD
# ==========================================

class ClassificationHead(nn.Module):

    def __init__(
        self,
        in_channels=256,
        hidden_channels=1280,
        num_classes=3,
        dropout=0.0
    ):

        super().__init__()

        # Conv 1x1 + BatchNorm + SiLU
        self.conv = Conv(
            c1=in_channels,
            c2=hidden_channels,
            k=1,
            s=1
        )

        # Global Average Pooling
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Dropout
        self.drop = nn.Dropout(
            p=dropout,
            inplace=True
        )

        # Fully Connected
        self.linear = nn.Linear(
            hidden_channels,
            num_classes
        )

    # ======================================
    # Forward Classification Head
    # ======================================

    def forward(self, x):

        x = self.conv(x)

        x = self.pool(x)

        x = x.flatten(1)

        x = self.drop(x)

        logits = self.linear(x)

        return logits

    # ======================================
    # Lấy tensor trung gian
    # ======================================

    def stages(self, x):

        maps = {}

        maps["Head Input"] = x

        x = self.conv(x)

        maps["Head Conv"] = x

        x = self.pool(x)

        maps["Global Average Pooling"] = x.clone()

        x = x.flatten(1)

        maps["Flatten"] = x.clone()

        x = self.drop(x)

        maps["Dropout"] = x

        logits = self.linear(x)

        maps["Logits"] = logits

        maps["Softmax"] = torch.softmax(
            logits,
            dim=1
        )

        return maps


# ==========================================
# 2. YOLO11 MANUAL
# ==========================================

class YOLO11Manual(nn.Module):

    def __init__(
        self,
        num_classes=3,
        dropout=0.0
    ):

        super().__init__()

        self.num_classes = num_classes

        self.names = {
            i: str(i)
            for i in range(num_classes)
        }

        # Backbone tự viết
        self.backbone = YOLO11Backbone()

        # Classification Head tự viết
        self.head = ClassificationHead(
            in_channels=256,
            hidden_channels=1280,
            num_classes=num_classes,
            dropout=dropout
        )

    # ======================================
    # 3. Forward toàn bộ mô hình
    # ======================================

    def forward(self, x):

        # Trích xuất đặc trưng
        features = self.backbone(x)

        # Phân loại
        logits = self.head(features)

        return logits

    # ======================================
    # 4. Dự đoán xác suất
    # ======================================

    @torch.inference_mode()
    def predict_proba(self, x):

        self.eval()

        logits = self(x)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        return probabilities

    # ======================================
    # 5. Dự đoán nhãn
    # ======================================

    @torch.inference_mode()
    def predict(self, x):

        probabilities = self.predict_proba(x)

        confidence, class_id = torch.max(
            probabilities,
            dim=1
        )

        return {

            "class_id": class_id,

            "confidence": confidence,

            "probabilities": probabilities
        }

    # ======================================
    # 6. Lấy tensor trung gian
    # ======================================

    def stages(self, x):

        features = {}

        features["Input"] = x

        backbone_maps = self.backbone.stages(x)

        for index, tensor in backbone_maps.items():

            features[f"Layer {index}"] = tensor

        backbone_output = backbone_maps[9]

        head_maps = self.head.stages(
            backbone_output
        )

        features.update(head_maps)

        return features

    # ======================================
    # 7. Nạp trọng số từ YOLO11 gốc
    # ======================================

    def load_from_yolo(self, original_model):

        print("\nLoading Backbone weights...")

        self.backbone.load_from_yolo(
            original_model
        )

        print("\nLoading Head weights...")

        original_head = original_model.model[10]

        if (
            original_head.linear.out_features
            != self.num_classes
        ):

            raise ValueError(
                "Number of classes mismatch"
            )

        # Sao chép toàn bộ trọng số Head
        self.head.load_state_dict(
            original_head.state_dict(),
            strict=True
        )

        # Đồng bộ cấu hình BatchNorm
        self.head.conv.bn.eps = (
            original_head.conv.bn.eps
        )

        self.head.conv.bn.momentum = (
            original_head.conv.bn.momentum
        )

        # Đồng bộ Dropout
        self.head.drop.p = original_head.drop.p

        # Sao chép tên class
        names = original_model.names

        if isinstance(names, dict):

            self.names = {
                int(k): v
                for k, v in names.items()
            }

        else:

            self.names = dict(enumerate(names))

        print("Classes:", self.names)

        print("Dropout:", self.head.drop.p)

        print("All weights loaded successfully")

        return self

    # ======================================
    # 8. Lưu mô hình Manual
    # ======================================

    def checkpoint_state(self, image_size=224):

        bn_config = {}

        for name, module in self.named_modules():

            if isinstance(module, nn.BatchNorm2d):

                bn_config[name] = {

                    "eps": module.eps,

                    "momentum": module.momentum
                }

        return {

            "state_dict": self.state_dict(),

            "num_classes": self.num_classes,

            "names": self.names,

            "dropout": self.head.drop.p,

            "bn_config": bn_config,

            "image_size": image_size
        }

    def save_manual(self, path):
        torch.save(self.checkpoint_state(), path)

        print("\nSaved manual model:", path)

    # ======================================
    # 9. Load lại mô hình Manual
    # ======================================

    @classmethod
    def load_manual(cls, path, device="cpu"):

        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=True
        )

        model = cls(
            num_classes=checkpoint["num_classes"],
            dropout=checkpoint["dropout"]
        )

        model.load_state_dict(
            checkpoint["state_dict"],
            strict=True
        )

        model.names = checkpoint["names"]
        model.image_size = checkpoint.get("image_size", 224)

        modules = dict(model.named_modules())

        # Khôi phục cấu hình BatchNorm
        for name, config in checkpoint[
            "bn_config"
        ].items():

            modules[name].eps = config["eps"]

            modules[name].momentum = (
                config["momentum"]
            )

        model = model.to(device)

        model.eval()

        return model


# ==========================================
# 10. CHẠY THỬ
# ==========================================

@torch.inference_mode()
def main():

    torch.manual_seed(42)

    model = YOLO11Manual(
        num_classes=3
    ).eval()

    x = torch.randn(
        1,
        3,
        224,
        224
    )

    print("=" * 75)
    print("YOLO11 MANUAL CLASSIFICATION")
    print("=" * 75)

    logits = model(x)

    probabilities = model.predict_proba(x)

    prediction = model.predict(x)

    stages = model.stages(x)

    print("\n--- TENSOR SHAPES ---")

    for name, tensor in stages.items():

        print(
            f"{name:<30}"
            f"{tuple(tensor.shape)}"
        )

    print("\n" + "=" * 75)
    print("PARAMETERS")
    print("=" * 75)

    print(
        "Backbone:",
        count_parameters(model.backbone)
    )

    print(
        "Head Conv:",
        count_parameters(model.head.conv)
    )

    print(
        "Linear:",
        count_parameters(model.head.linear)
    )

    print(
        "Classification Head:",
        count_parameters(model.head)
    )

    print(
        "Total parameters:",
        count_parameters(model)
    )

    print("\n" + "=" * 75)
    print("PREDICTION")
    print("=" * 75)

    print("Logits:", logits)

    print("Probabilities:", probabilities)

    print(
        "Class ID:",
        prediction["class_id"].item()
    )

    print(
        "Confidence:",
        prediction["confidence"].item()
    )

    print(
        "Probability sum:",
        probabilities.sum().item()
    )

    # Kiểm tra kích thước
    assert logits.shape == (1, 3)

    assert probabilities.shape == (1, 3)

    # Kiểm tra Softmax
    torch.testing.assert_close(
        probabilities.sum(dim=1),
        torch.ones(1)
    )

    # Kiểm tra Forward
    torch.testing.assert_close(
        logits,
        stages["Logits"]
    )

    print("\nYOLO11 MANUAL FORWARD: PASS")


if __name__ == "__main__":

    main()
