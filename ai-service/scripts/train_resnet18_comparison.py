"""Train/evaluate a ResNet-18 comparison model using the TV1 manifest.

The script is intentionally offline and reproducible. It requires a TV1 manifest
with columns: file,class_key,split. The YOLO manifest may have additional
columns, so extra fields are ignored.

Example:
  python scripts/train_resnet18_comparison.py \
    --manifest ../vision-data/manifest.csv \
    --data-root ../vision-data \
    --output-dir ../vision-output/resnet18-v1
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class ManifestDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], root: Path, class_to_id: dict[str, int], transform):
        self.rows = rows
        self.root = root
        self.class_to_id = class_to_id
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(self.root / row["file"]).convert("RGB")
        return self.transform(image), self.class_to_id[row["class_key"]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"file", "class_key", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest must contain columns: {sorted(required)}")
    return rows


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    rows = load_manifest(args.manifest)
    class_keys = sorted({row["class_key"] for row in rows if row["split"] != "test" or row["class_key"]})
    class_to_id = {name: index for index, name in enumerate(class_keys)}
    id_to_class = {index: name for name, index in class_to_id.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if not train_rows or not val_rows:
        raise ValueError("Manifest needs non-empty train and val splits.")

    train_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    train_dataset = ManifestDataset(train_rows, args.data_root, class_to_id, train_transform)
    val_dataset = ManifestDataset(val_rows, args.data_root, class_to_id, eval_transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(class_keys))
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_f1 = -1.0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        predictions: list[int] = []
        targets: list[int] = []
        with torch.no_grad():
            for images, labels in val_loader:
                logits = model(images.to(device))
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
                targets.extend(labels.tolist())
        macro_f1 = f1_score(targets, predictions, average="macro")
        print(f"epoch={epoch + 1} val_macro_f1={macro_f1:.6f}")
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save(model.state_dict(), args.output_dir / "resnet18.pt")

    model.load_state_dict(torch.load(args.output_dir / "resnet18.pt", map_location=device))
    model.eval()

    def evaluate(split_rows: list[dict[str, str]]) -> dict:
        if not split_rows:
            return {}
        dataset = ManifestDataset(split_rows, args.data_root, class_to_id, eval_transform)
        loader = DataLoader(dataset, batch_size=args.batch_size)
        predictions: list[int] = []
        targets: list[int] = []
        confidences: list[float] = []
        with torch.no_grad():
            for images, labels in loader:
                probabilities = torch.softmax(model(images.to(device)), dim=1)
                predicted = probabilities.argmax(dim=1)
                predictions.extend(predicted.cpu().tolist())
                targets.extend(labels.tolist())
                confidences.extend(probabilities.max(dim=1).values.cpu().tolist())

        return {
            "macro_f1": f1_score(targets, predictions, average="macro"),
            "confusion_matrix": confusion_matrix(
                targets, predictions, labels=list(range(len(class_keys)))
            ).tolist(),
            "classification_report": classification_report(
                targets, predictions, target_names=class_keys, output_dict=True
            ),
            "image_count": len(split_rows),
            "predictions": [
                {
                    "file": row["file"],
                    "target": row["class_key"],
                    "predicted": id_to_class[predicted],
                    "confidence": confidence,
                }
                for row, predicted, confidence in zip(split_rows, predictions, confidences)
            ],
        }

    report = {
        "model": "resnet18",
        "model_version": "resnet18-v1",
        "seed": args.seed,
        "image_size": args.image_size,
        "class_keys": class_keys,
        "validation": evaluate(val_rows),
        "test": evaluate(test_rows),
    }
    (args.output_dir / "evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "class_keys.json").write_text(
        json.dumps(class_keys, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
