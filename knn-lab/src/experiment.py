"""Đọc dữ liệu, chọn K trên val và đánh giá riêng trên test."""

import csv
import hashlib
import json
import platform
import re
from pathlib import Path

import numpy as np

from .features import LABELS, extract
from .knn import SPATIAL, ManualKNN

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def samples(folder: Path):
    """Kiểm tra ba thư mục nhãn và duyệt ảnh theo thứ tự cố định."""
    if not folder.is_dir():
        raise ValueError(f"Không tìm thấy thư mục {folder}.")
    found = {p.name for p in folder.iterdir() if p.is_dir()}
    if found != set(LABELS):
        raise ValueError(f"{folder} cần đúng ba thư mục {LABELS}, tìm thấy {sorted(found)}.")
    for label in LABELS:
        paths = sorted(p for p in (folder / label).iterdir()
                       if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not paths:
            raise ValueError(f"Chưa có ảnh trong {folder / label}.")
        for path in paths:
            yield path, label


def source_id(path):
    stamp = re.search(r"_(\d{8}_\d{6}_\d{6})_", path.name)
    return stamp[1] if stamp else path.parent.name + "/" + path.name


def read_split(folder, *, spatial=False):
    features, labels = [], []
    digest = hashlib.sha256()
    for path, label in samples(folder):
        vector = extract(path, spatial=spatial)
        features.append(vector)
        labels.append(label)
        digest.update(path.relative_to(folder).as_posix().encode("utf-8"))
        digest.update(vector.tobytes())
    return np.stack(features), labels, digest.hexdigest()


def metrics(actual, predicted):
    """Ma trận có hàng là nhãn thật, cột là dự đoán."""
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for truth, guess in zip(actual, predicted, strict=True):
        matrix[LABELS.index(truth), LABELS.index(guess)] += 1
    if not matrix.sum():
        raise ValueError("Không có mẫu để đánh giá.")
    scores = {}
    for i, label in enumerate(LABELS):
        tp = int(matrix[i, i])
        support = int(matrix[i, :].sum())
        count = int(matrix[:, i].sum())
        scores[label] = {
            "precision": tp / count if count else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + count) if support + count else 0.0,
        }
    return {
        "accuracy": float(matrix.trace() / matrix.sum()),
        "macro_f1": sum(row["f1"] for row in scores.values()) / len(LABELS),
        "labels": LABELS, "confusion_matrix": matrix.tolist(), "per_class": scores,
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_manifest(data, splits):
    """Đối chiếu nhãn, nội dung và nhóm giữa các tập trong bản xuất của nhóm."""
    manifest = data.parent / "manifest.csv"
    if not manifest.exists():
        return {}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed, seen = {}, {}
    for row in rows:
        key = row["image"].replace("\\", "/")
        if key in indexed:
            raise ValueError(f"Ảnh lặp trong manifest: {key}")
        indexed[key] = row
        for field in ("sha256", "source_id", "cup_id", "session_id"):
            group = row.get(field)
            if group and seen.setdefault((field, group), row["split"]) != row["split"]:
                raise ValueError(f"Trùng {field} giữa các tập: {group}")
    for split in splits:
        paths = list(samples(data / split))
        if len(paths) != sum(row["split"] == split for row in rows):
            raise ValueError(f"Số ảnh {split} không khớp manifest.")
        for path, label in paths:
            key = path.relative_to(data.parent).as_posix()
            row = indexed.get(key)
            if not row or row["label"] != label or row["split"] != split:
                raise ValueError(f"Sai đường dẫn, tập hoặc nhãn: {key}")
            if row.get("sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Ảnh đã thay đổi: {key}")
    return indexed


def group_ids(data, split, manifest):
    return [manifest.get(p.relative_to(data.parent).as_posix(), {}).get("source_id") or source_id(p)
            for p, _ in samples(data / split)]


def train(data: Path, model_path: Path, results: Path):
    """Chọn K và khoảng cách trên validation. Không đọc ảnh test."""
    manifest = verify_manifest(data, ("train", "val"))
    X, y, train_id = read_split(data / "train", spatial=True)
    X_val, y_val, _ = read_split(data / "val", spatial=True)
    sources = group_ids(data, "train", manifest)
    val_sources = set(group_ids(data, "val", manifest))
    if any(re.fullmatch(r"\d{8}_\d{6}_\d{6}", g) for g in set(sources) & val_sources):
        raise ValueError("Ảnh cùng nguồn xuất hiện trong train và val.")
    rows = []
    for k in (1, 3, 5, 7, 9):
        if k > len(set(sources)):
            continue
        model = ManualKNN(k, spatial=True).fit(X, y, sources)
        predictions = [model.predict_one(x)[0] for x in X_val]
        scores = metrics(y_val, predictions)
        rows.append({"k": k, "accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"]})

    # Nếu một lớp có dưới ba nguồn, lớp ấy không thể đạt đồng thuận 3/3.
    prefer_three = all(len({g for g, label in zip(sources, y) if label == name}) >= 3
                       for name in LABELS)
    best = max(rows, key=lambda row: (row["macro_f1"], prefer_three and row["k"] == 3, -row["k"]))
    model = ManualKNN(best["k"], spatial=True).fit(X, y, sources)
    distances = [model.predict_vector(x)[2] for x in X_val]
    model.limit = float(np.percentile(distances, 95))
    info = {
        "selected_k": best["k"], "criterion": "max val macro_f1, prefer k=3 if >=3 sources/class, then min k",
        "train_id": train_id, "config": SPATIAL, "train_sources": len(set(sources)),
        "val_sources": len(val_sources), "val_distance_p95": model.limit,
        "train_counts": {name: y.count(name) for name in LABELS},
        "val_counts": {name: y_val.count(name) for name in LABELS},
        "validation": rows,
    }
    results.mkdir(parents=True, exist_ok=True)
    write_csv(results / "knn_val_k.csv", rows)
    model.save(model_path, train_id)
    (results / "knn_train_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    info["report"] = evaluate(data, model_path, results, split="val")
    return info


def evaluate(data: Path, model_path: Path, results: Path, split="test"):
    """Đo trên từng ảnh sau một lần chạy làm nóng."""
    if split not in ("val", "test"):
        raise ValueError("Chỉ đánh giá trên val hoặc test.")
    verify_manifest(data, (split,))
    model = ManualKNN.load(model_path)
    images = list(samples(data / split))
    model.predict_image(images[0][0])
    rows = []
    for path, label in images:
        prediction = model.predict_image(path)
        rows.append({
            "image": path.relative_to(data).as_posix(), "actual": label,
            "knn": prediction["predicted"], "knn_vote": prediction["score"],
            "knn_ms": prediction["latency_ms"],
            "nearest_distance": prediction["nearest_distance"],
            "status": prediction["status"], "reason": prediction["reason"],
        })
    report = metrics([row["actual"] for row in rows], [row["knn"] for row in rows])
    times = [row["knn_ms"] for row in rows]
    automatic = [r for r in rows if r["status"] == "OK"]
    wrong = sum(r["knn"] != r["actual"] for r in automatic)
    # Với mỗi ảnh, giả lập lần lượt cả hai món đặt sai.
    report.update(split=split, version=model.config["version"], threshold=model.limit,
                  checkpoint_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  model_bytes=model_path.stat().st_size, cpu=platform.processor(),
                  auto_count=len(automatic), coverage=len(automatic)/len(rows),
                  auto_errors=wrong, auto_error_rate=wrong/len(automatic) if automatic else None,
                  simulated_false_accept_rate=wrong/(len(rows)*(len(LABELS)-1)),
                  k=model.k, n=len(rows), median_ms=float(np.median(times)),
                  p95_ms=float(np.percentile(times, 95)))
    results.mkdir(parents=True, exist_ok=True)
    prefix = "knn_val_predictions" if split == "val" else "knn_test"
    write_csv(results / f"{prefix}.csv", rows)
    name = "knn_val_report" if split == "val" else "knn_test"
    (results / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
