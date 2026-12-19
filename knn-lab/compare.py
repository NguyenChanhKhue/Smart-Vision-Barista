"""Ghép hai CSV theo đường dẫn ảnh, không cần cài YOLO để so sánh."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from src.experiment import metrics, write_csv
from src.features import LABELS


def load(path, model, split):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            image = row["image"].replace("\\", "/").removeprefix("dataset/")
            if not image.startswith(split + "/") or image in rows:
                raise ValueError(f"Sai tập hoặc ảnh lặp: {image}")
            if row["actual"] not in LABELS or row[model] not in LABELS:
                raise ValueError(f"Nhãn không hỗ trợ: {image}")
            score = float(row["knn_vote" if model == "knn" else "yolo_score"])
            ms = float(row[model + "_ms"])
            if not (0 <= score <= 1 and math.isfinite(ms) and ms >= 0):
                raise ValueError(f"Điểm hoặc thời gian không hợp lệ: {image}")
            rows[image] = row
    return rows


def compare(knn_path, yolo_path, split, results):
    knn = load(knn_path, "knn", split)
    yolo = load(yolo_path, "yolo", split)
    if not knn or knn.keys() != yolo.keys():
        raise ValueError("Hai tệp phải có cùng danh sách ảnh và không được rỗng.")
    merged = []
    for image, row in knn.items():
        other = yolo[image]
        if row["actual"] != other["actual"]:
            raise ValueError(f"Khác nhãn thật: {image}")
        merged.append(dict(image=image, actual=row["actual"], knn=row["knn"],
                           knn_vote=row["knn_vote"], knn_ms=row["knn_ms"],
                           yolo=other["yolo"], yolo_score=other["yolo_score"], yolo_ms=other["yolo_ms"]))
    report = {"split": split, "n": len(merged)}
    for model in ("knn", "yolo"):
        scores = metrics([r["actual"] for r in merged], [r[model] for r in merged])
        times = [float(r[model + "_ms"]) for r in merged]
        scores.update(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))
        report[model] = scores
    results.mkdir(parents=True, exist_ok=True)
    write_csv(results / f"comparison_{split}.csv", merged)
    (results / f"comparison_{split}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--yolo", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results/v2"))
    args = parser.parse_args()
    filename = "knn_val_predictions.csv" if args.split == "val" else "knn_test.csv"
    try:
        print(json.dumps(compare(args.results / filename, args.yolo, args.split, args.results), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
