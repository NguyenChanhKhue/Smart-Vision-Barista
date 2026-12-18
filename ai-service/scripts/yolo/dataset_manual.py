"""Dataset, kiểm tra dữ liệu và DataLoader cho huấn luyện YOLO11 Manual."""

import hashlib
import random
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from ultralytics.data.augment import classify_transforms
from ultralytics.data.dataset import ClassificationDataset
from ultralytics.data.utils import IMG_FORMATS

SPLITS = ("train", "val", "test")
SOURCE_ID = re.compile(r"\d{8}_\d{6}_\d{6}")
CAPTURE_WINDOW_SECONDS = 60


def read_rgb(path):
    # Trùng đường đọc ảnh của evaluate_manual và ClassificationDataset Validation.
    bgr = ClassificationDataset.imread(str(path))
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def make_datasets(root, image_size):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.80, 1.0), ratio=(0.90, 1.10)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(5, interpolation=transforms.InterpolationMode.BILINEAR, fill=114),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.01),
        transforms.ToTensor(),
        # Giữ thang RGB [0, 1] như pretrained và Validation Ultralytics hiện tại.
        transforms.Normalize((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    ])
    validation_transform = classify_transforms(image_size)
    datasets = {}
    for split in SPLITS:
        path = root / split
        if split == "test" and not path.exists():
            continue
        if not path.is_dir():
            raise ValueError(f"Thiếu thư mục dữ liệu {path}")
        datasets[split] = ImageFolder(
            path, loader=read_rgb, is_valid_file=is_image,
            transform=train_transform if split == "train" else validation_transform,
            allow_empty=split != "train",
        )
        if datasets[split].class_to_idx != datasets["train"].class_to_idx:
            raise ValueError(f"Mapping {split} khác train: {datasets[split].class_to_idx}")
        if len(datasets[split]) == 0:
            raise ValueError(f"Không tìm thấy ảnh tại {path}")
    if len(datasets["train"].classes) < 2:
        raise ValueError("Cần ít nhất hai lớp để huấn luyện phân loại")
    return datasets


def is_image(path):
    return Path(path).suffix[1:].lower() in IMG_FORMATS


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def make_loaders(datasets, batch_size, workers, pin_memory, seed):
    # Dùng generator riêng để resume khôi phục đúng thứ tự shuffle ở epoch tiếp theo.
    train_generator = torch.Generator().manual_seed(seed)
    loaders = {
        split: DataLoader(
            dataset, batch_size=batch_size, shuffle=split == "train", num_workers=workers,
            pin_memory=pin_memory, worker_init_fn=seed_worker,
            generator=train_generator if split == "train" else torch.Generator().manual_seed(seed),
        ) for split, dataset in datasets.items()
    }
    return loaders, train_generator


def audit_data(root, datasets):
    # Hash tệp và pixel RGB phát hiện hai dạng trùng chính xác. ID bắt các biến thể cùng ảnh nguồn.
    keys = ("sha256", "rgb_pixels", "source_id")
    signatures = {}
    captures = {}
    counts = {}
    invalid = []
    manifest = hashlib.sha256()
    for split, dataset in datasets.items():
        signatures[split] = {key: defaultdict(list) for key in keys}
        captures[split] = defaultdict(dict)
        counts[split] = dict.fromkeys(dataset.classes, 0)
        for filename, label in dataset.samples:
            path = Path(filename)
            relative = path.relative_to(root).as_posix()
            counts[split][dataset.classes[label]] += 1
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                with Image.open(path) as image:
                    image.verify()
                rgb = read_rgb(path)
                pixels = hashlib.sha256(rgb.tobytes()).hexdigest()
            except (OSError, ValueError, SyntaxError, cv2.error) as error:
                invalid.append({"path": relative, "error": str(error)})
                continue
            manifest.update(f"{relative}\0{label}\0{digest}\n".encode())
            signatures[split]["sha256"][digest].append(relative)
            signatures[split]["rgb_pixels"][(rgb.size, pixels)].append(relative)
            source_id = SOURCE_ID.search(path.name)
            if source_id:
                signatures[split]["source_id"][source_id.group()].append(relative)
                try:
                    timestamp = datetime.strptime(source_id.group(), "%Y%m%d_%H%M%S_%f")
                except ValueError:
                    continue
                captures[split][dataset.classes[label]].setdefault(timestamp, relative)
    duplicates = {}
    for first, second in combinations(datasets, 2):
        duplicates[f"{first}_vs_{second}"] = {
            key: [signatures[first][key][value] + signatures[second][key][value]
                  for value in sorted(signatures[first][key].keys() & signatures[second][key].keys())]
            for key in keys
        }
    within_split = {
        split: {key: sum(len(paths) > 1 for paths in split_signatures[key].values()) for key in keys}
        for split, split_signatures in signatures.items()
    }
    return {
        "class_to_idx": datasets["train"].class_to_idx, "counts": counts, "invalid_images": invalid,
        "train_max_to_min_class_ratio": max(counts["train"].values()) / min(counts["train"].values()),
        "source_id_counts": {split: len(values["source_id"]) for split, values in signatures.items()},
        "within_split_duplicate_groups": within_split, "cross_split_duplicates": duplicates,
        "capture_window_seconds": CAPTURE_WINDOW_SECONDS, "close_capture_candidates": find_close_captures(captures),
        "manifest_sha256": manifest.hexdigest(),
    }


def find_close_captures(captures):
    # Hai mã khác nhau vẫn có thể thuộc cùng một lần chụp. Tìm ảnh cùng lớp gần thời điểm nhất giữa các split.
    comparisons = {}
    for first, second in combinations(captures, 2):
        candidates = []
        for name in captures[first].keys() & captures[second].keys():
            source = captures[first][name]
            times = sorted(source)
            for timestamp, path in captures[second][name].items():
                index = bisect_left(times, timestamp)
                nearest = min(times[max(0, index - 1):index + 1], key=lambda time: abs(time - timestamp))
                seconds = abs((timestamp - nearest).total_seconds())
                if seconds <= CAPTURE_WINDOW_SECONDS:
                    candidates.append({"class": name, "seconds_apart": seconds, first: source[nearest], second: path})
        comparisons[f"{first}_vs_{second}"] = sorted(candidates, key=lambda item: item["seconds_apart"])
    return comparisons


def plot_data(output, datasets, audit, batch_size, seed):
    from matplotlib import pyplot as plt

    names = datasets["train"].classes
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for index, (split, counts) in enumerate(audit["counts"].items()):
        bars = ax.bar(np.arange(len(names)) + (index - 1) * 0.25, [counts[name] for name in names], 0.25, label=split)
        ax.bar_label(bars)
    ax.set(xticks=range(len(names)), xticklabels=names, ylabel="Số ảnh", title="Phân bố dữ liệu theo lớp")
    ax.legend()
    fig.savefig(output / "01_dataset_distribution.png", dpi=140)
    plt.close(fig)

    train = datasets["train"]
    preview_size = min(8, batch_size, len(train))
    examples = {}
    for path, label in train.samples:
        examples.setdefault(label, path)
    columns = max(2, min(4, len(names)), (preview_size + 1) // 2)
    fig, axes = plt.subplots(4, columns, figsize=(3 * columns, 9), layout="constrained", squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    # Dùng luồng RNG riêng cho preview để chuỗi augmentation của training giữ nguyên.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for column, (label, path) in enumerate(list(examples.items())[:columns]):
            image = read_rgb(path)
            axes[0, column].imshow(image)
            axes[0, column].set_title(f"Ảnh gốc · {names[label]}")
            axes[1, column].imshow(train.transform(image).permute(1, 2, 0))
            axes[1, column].set_title("Sau augmentation")
        preview = DataLoader(train, batch_size=preview_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
        images, labels = next(iter(preview))
    for ax, image, label in zip(axes[2:].flat, images, labels):
        ax.imshow(image.permute(1, 2, 0))
        ax.set_title(f"Batch train · {names[int(label)]}")
    fig.savefig(output / "02_augmentation_examples.png", dpi=140)
    plt.close(fig)
