"""Chuẩn bị bản xuất Roboflow theo phiên chụp, giữ nguyên thư mục train gốc."""

import csv
import hashlib
import re
import shutil
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from src.experiment import EXTENSIONS
from src.features import LABELS, extract

SPLITS = ("train", "val", "test")
RATIOS = np.array([0.70, 0.15, 0.15])
STAMP = re.compile(r"_(\d{8}_\d{6}_\d{6})_")
SEED = 42


def scan(root):
    """Dùng nhãn thư mục. Mã thời điểm chụp gom các bản tăng cường cùng nguồn."""
    rows = []
    seen = {}
    for path in sorted((root / "train").rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        label = "ca_phe_den" if path.parent.name == "cafe_den" else path.parent.name
        match = STAMP.search(path.name)
        if label not in LABELS or not match or path.suffix.lower() not in EXTENSIONS:
            raise ValueError(f"Kiểm tra tên, nhãn và định dạng ảnh: {path}")
        if not np.isfinite(extract(path)).all():
            raise ValueError(f"Ảnh không hợp lệ: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Ảnh trùng nội dung: {path} và {seen[digest]}")
        seen[digest] = path
        rows.append(dict(image="", label=label, size="", cup_id="", session_id="",
                         split="", source_id=match[1], source=path.relative_to(root).as_posix(),
                         sha256=digest))
    if not rows:
        raise ValueError("Không tìm thấy ảnh Roboflow trong train/.")
    return rows


def group_sessions(rows):
    """Ước lượng phiên theo khoảng nghỉ trên 30 phút giữa hai lần chụp."""
    previous = None
    labels = {}
    for row in sorted(rows, key=lambda r: r["source_id"]):
        source = row["source_id"]
        if labels.setdefault(source, row["label"]) != row["label"]:
            raise ValueError(f"Cùng mã ảnh gốc nhưng khác nhãn: {source}")
        stamp = datetime.strptime(source, "%Y%m%d_%H%M%S_%f")
        if previous is None or stamp - previous > timedelta(minutes=30):
            session = source
        row["session_id"] = session
        previous = stamp


def assign_splits(rows):
    """Chọn cách chia gần tỷ lệ mục tiêu chỉ dựa trên số ảnh và nhãn."""
    sessions = sorted({row["session_id"] for row in rows})
    counts = np.zeros((len(sessions), len(LABELS)), dtype=int)
    for row in rows:
        counts[sessions.index(row["session_id"]), LABELS.index(row["label"])] += 1
    totals = counts.sum(axis=0)
    if np.any((counts > 0).sum(axis=0) < 3):
        raise ValueError("Mỗi loại đồ uống cần ít nhất ba phiên để chia đủ ba tập.")
    rng = np.random.default_rng(SEED)
    best = None
    for _ in range(64):
        # Mỗi cột đại diện cho cả một phiên. Không dùng kết quả mô hình để chia.
        candidates = rng.choice(3, size=(1024, len(sessions)), p=RATIOS)
        sizes = np.stack([(candidates == i) @ counts for i in range(3)], axis=1)
        error = ((sizes / totals - RATIOS[:, None]) ** 2).sum(axis=(1, 2))
        error[(sizes == 0).any(axis=(1, 2))] = np.inf
        idx = error.argmin()
        if np.isfinite(error[idx]) and (best is None or error[idx] < best[0]):
            best = error[idx], candidates[idx].copy()
    if best is None:
        raise ValueError("Không tìm được cách chia đủ nhãn cho cả ba tập.")
    mapping = dict(zip(sessions, best[1]))
    for row in rows:
        row["split"] = SPLITS[mapping[row["session_id"]]]
        filename = Path(row["source"]).name
        row["image"] = f"dataset/{row['split']}/{row['label']}/{filename}"


def prepare(root):
    rows = scan(root)
    group_sessions(rows)
    assign_splits(rows)
    expected = {root / row["image"]: row["sha256"] for row in rows}
    if len(expected) != len(rows):
        raise ValueError("Trùng đường dẫn ảnh đích.")
    for path in (root / "dataset").rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            if expected.get(path) != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"Dataset đã có ảnh khác với lần chia này: {path}")
    manifest = root / "manifest.csv"
    if manifest.exists():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            if list(csv.DictReader(stream)) != rows:
                raise ValueError("manifest.csv đã thay đổi. Giữ nguyên dữ liệu hiện có.")
    for row in rows:
        dest = root / row["image"]
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not dest.exists():
            shutil.copyfile(root / row["source"], dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Sao chép không toàn vẹn: {dest}")
    if not manifest.exists():
        with manifest.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for split in SPLITS:
        subset = [row for row in rows if row["split"] == split]
        print(split, len(subset), dict(Counter(r["label"] for r in subset)),
              "sources", len({r["source_id"] for r in subset}),
              "sessions", len({r["session_id"] for r in subset}))


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
