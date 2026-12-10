"""Explore and reproduce the YOLO11 classification head on CPU."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from ultralytics import YOLO
from ultralytics.data.augment import classify_transforms


class ManualClassifyHead(nn.Module):
    """Rebuild the classification head with PyTorch primitives."""

    def __init__(self, original):
        super().__init__()
        layer = original.conv.conv
        self.conv = nn.Conv2d(
            layer.in_channels,
            layer.out_channels,
            layer.kernel_size,
            stride=layer.stride,
            padding=layer.padding,
            dilation=layer.dilation,
            groups=layer.groups,
            bias=layer.bias is not None,
        )
        self.bn = nn.BatchNorm2d(
            layer.out_channels, eps=original.conv.bn.eps, momentum=original.conv.bn.momentum
        )
        self.activation = nn.SiLU()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(original.drop.p)
        self.linear = nn.Linear(original.linear.in_features, original.linear.out_features)

        self.conv.load_state_dict(layer.state_dict())
        self.bn.load_state_dict(original.conv.bn.state_dict())
        self.linear.load_state_dict(original.linear.state_dict())

    def forward(self, features):
        features = self.activation(self.bn(self.conv(features)))
        summary = self.pool(features).flatten(start_dim=1)
        return self.linear(self.dropout(summary))


def load_models(weights):
    reference = YOLO(str(weights), task="classify").model.float().cpu().eval()
    layers = list(reference.model)
    if type(layers[-1]).__name__ != "Classify" or any(layer.f != -1 for layer in layers):
        raise ValueError("This lab expects the sequential YOLO11 classification model.")
    original_head = layers[-1]
    if not isinstance(original_head.conv.act, nn.SiLU) or not hasattr(original_head.conv, "bn"):
        raise ValueError("Use the original unfused YOLO11 classification .pt checkpoint.")
    names = [reference.names[index] for index in range(original_head.linear.out_features)]
    backbone = nn.Sequential(*layers[:-1]).eval().requires_grad_(False)
    return reference, backbone, ManualClassifyHead(original_head).eval(), names


def make_loader(args, split, names, shuffle=False):
    dataset = ImageFolder(Path(args.data) / split, transform=classify_transforms(args.imgsz))
    if set(dataset.classes) != set(names):
        raise ValueError(f"{split}: expected classes {names}, found {dataset.classes}")
    remap = torch.tensor([names.index(label) for label in dataset.classes])
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=shuffle, num_workers=0)
    return loader, remap


def inspect_layers(reference, names, size):
    hooks = []
    for index, layer in enumerate(reference.model):
        def report(module, inputs, output, layer_index=index):
            tensors = output if isinstance(output, (list, tuple)) else (output,)
            shapes = [tuple(t.shape) for t in tensors]
            params = sum(p.numel() for p in module.parameters())
            print(f"{layer_index:2} {type(module).__name__:12} in={tuple(inputs[0].shape)} "
                  f"out={shapes} params={params:,}")
        hooks.append(layer.register_forward_hook(report))
    try:
        with torch.inference_mode():
            reference(torch.zeros(1, 3, size, size))
    finally:
        for hook in hooks:
            hook.remove()
    print("Model class order:", names)


def score(expected, predicted, classes):
    matrix = [[0 for _ in classes] for _ in classes]
    for true_id, predicted_id in zip(expected, predicted):
        matrix[true_id][predicted_id] += 1
    f1_scores = []
    for index, row in enumerate(matrix):
        actual_count = sum(row)
        predicted_count = sum(r[index] for r in matrix)
        denom = actual_count + predicted_count
        f1_scores.append(2 * row[index] / denom if denom else 0.0)
    accuracy = sum(row[i] for i, row in enumerate(matrix)) / len(expected)
    return accuracy, sum(f1_scores) / len(classes), matrix


def show_metrics(label, expected, predicted, names):
    accuracy, macro_f1, matrix = score(expected, predicted, names)
    correct = sum(a == b for a, b in zip(expected, predicted))
    print(f"{label}: accuracy={accuracy:.2%} ({correct}/{len(expected)}), macro_f1={macro_f1:.4f}")
    print("Confusion matrix; rows=actual, columns=predicted:", names)
    for name, row in zip(names, matrix):
        print(f"  {name:15} {row}")


@torch.inference_mode()
def compare(args, reference, backbone, head, names, parity):
    loader, remap = make_loader(args, args.split, names)
    if not parity:
        saved = torch.load(args.head, map_location="cpu", weights_only=True)
        if saved["classes"] != names or saved["imgsz"] != args.imgsz:
            raise ValueError("Saved head uses different classes or image size.")
        head.load_state_dict(saved["state_dict"])
    expected, reference_labels, manual_labels = [], [], []
    max_delta = 0.0
    for images, targets in loader:
        reference_probs, reference_logits = reference(images)
        manual_logits = head(backbone(images))
        manual_probs = manual_logits.softmax(dim=1)
        if parity:
            torch.testing.assert_close(manual_logits, reference_logits, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(manual_probs, reference_probs, rtol=1e-5, atol=1e-6)
        max_delta = max(max_delta, (reference_probs - manual_probs).abs().max().item())
        expected.extend(remap[targets].tolist())
        reference_labels.extend(reference_probs.argmax(dim=1).tolist())
        manual_labels.extend(manual_probs.argmax(dim=1).tolist())
    show_metrics("Original", expected, reference_labels, names)
    show_metrics("Manual", expected, manual_labels, names)
    agree = sum(a == b for a, b in zip(reference_labels, manual_labels))
    print(f"Same predicted label: {agree}/{len(expected)}; max probability delta: {max_delta:.8g}")
    if args.csv:
        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "actual", "original", "manual"])
            for sample, truth, original, manual in zip(
                loader.dataset.samples, expected, reference_labels, manual_labels
            ):
                writer.writerow([sample[0], names[truth], names[original], names[manual]])
        print("Predictions:", path)


@torch.no_grad()
def validate(backbone, head, loader, remap):
    head.eval()
    correct = 0
    for images, local_targets in loader:
        labels = remap[local_targets]
        correct += (head(backbone(images)).argmax(dim=1) == labels).sum().item()
    return correct / len(loader.dataset)


def train(args, backbone, head, names):
    train_loader, train_map = make_loader(args, "train", names, shuffle=True)
    val_loader, val_map = make_loader(args, "val", names)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    best_accuracy = -1.0
    for epoch in range(1, args.epochs + 1):
        head.train()
        total_loss = 0.0
        for images, local_targets in train_loader:
            with torch.no_grad():
                features = backbone(images)
            labels = train_map[local_targets]
            optimizer.zero_grad()
            logits = head(features)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.numel()
        accuracy = validate(backbone, head, val_loader, val_map)
        print(f"Epoch {epoch}/{args.epochs} loss={total_loss / len(train_loader.dataset):.4f} "
              f"val_accuracy={accuracy:.2%}")
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            best_state = deepcopy(head.state_dict())
    destination = Path(args.head)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "classes": names, "imgsz": args.imgsz}, destination)
    print(f"Best epoch: {best_epoch}; val_accuracy={best_accuracy:.2%}; saved {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["inspect", "parity", "train", "evaluate"])
    parser.add_argument("--weights", default="runs/classify/runs/vision/drinks_smoke/weights/best.pt")
    parser.add_argument("--data", default="ai-service/datasets/drinks")
    parser.add_argument("--head", default="runs/yolo_lab/head_best.pt")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv")
    args = parser.parse_args()
    if min(args.imgsz, args.batch, args.epochs) < 1 or args.lr <= 0:
        parser.error("imgsz, batch, epochs and lr must be positive.")
    if args.imgsz % 32:
        parser.error("Use an image size divisible by 32, such as 224.")
    if not Path(args.weights).is_file():
        parser.error(f"Checkpoint not found: {args.weights}")
    torch.manual_seed(args.seed)
    reference, backbone, head, names = load_models(args.weights)
    if args.mode == "inspect":
        inspect_layers(reference, names, args.imgsz)
    elif args.mode == "train":
        train(args, backbone, head, names)
    else:
        compare(args, reference, backbone, head, names, parity=args.mode == "parity")


if __name__ == "__main__":
    main()
