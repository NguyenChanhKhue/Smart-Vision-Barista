"""Chạy từ knn-lab bằng lệnh python knn.py demo."""

import argparse
import json
import sys
from pathlib import Path

from src.experiment import evaluate, train
from src.knn import ManualKNN, euclidean_distances, nearest_vote


def demo():
    """Ví dụ tính tay 2 chiều, chỉ minh họa thuật toán."""
    X = [[1, 2], [2, 3], [5, 6], [6, 7], [7, 8]]
    y = ["ca_phe_den", "ca_phe_den", "tra_dao", "tra_dao", "tra_dao"]
    x = [5, 5]
    k = 3
    distances = euclidean_distances(X, x)
    label, ratio, _ = nearest_vote(X, y, x, k)
    return {
        "demo": "2D", "query": x, "k": k,
        "distances": dict(zip("ABCDE", distances.round(4).tolist())),
        "neighbors": [f"{'ABCDE'[i]} ({y[i]})" for i in distances.argsort(kind="stable")[:k]],
        "predicted": label, "vote_ratio": ratio,
    }


def main():
    parser = argparse.ArgumentParser(description="HSV + KNN")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Ví dụ tính tay không cần dataset")
    for name in ("train", "predict", "evaluate"):
        sub = commands.add_parser(name)
        sub.add_argument("--model", type=Path, default=Path("models/knn_v2.npz"))
        if name == "predict":
            sub.add_argument("--image", type=Path, required=True)
        else:
            sub.add_argument("--data", type=Path, default=Path("dataset"))
            sub.add_argument("--results", type=Path, default=Path("results/v2"))
            if name == "evaluate":
                sub.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            result = demo()
        elif args.command == "predict":
            result = ManualKNN.load(args.model).predict_image(args.image)
        elif args.command == "train":
            result = train(args.data, args.model, args.results)
        else:
            result = evaluate(args.data, args.model, args.results, args.split)
    except (ValueError, OSError) as exc:
        print(json.dumps({"status": "ERROR", "message": str(exc)}, ensure_ascii=False),
              file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    # Giữ JSON tiếng Việt hợp lệ cả khi PowerShell chuyển hướng đầu ra.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
