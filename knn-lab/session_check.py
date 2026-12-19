"""Kiểm tra độ ổn định trên train bằng cách lần lượt giữ lại từng phiên chụp."""

import json
from pathlib import Path

import numpy as np

from src.experiment import group_ids, metrics, read_split, samples, verify_manifest, write_csv
from src.knn import ManualKNN


def check(data, model_path, results):
    manifest = verify_manifest(data, ("train",))
    paths = [p for p, _ in samples(data / "train")]
    sessions = np.array([manifest[p.relative_to(data.parent).as_posix()]["session_id"] for p in paths])
    if "" in sessions or len(set(sessions)) < 2:
        raise ValueError("Cần ít nhất hai phiên trong manifest.")
    sources = np.array(group_ids(data, "train", manifest))
    checkpoint = ManualKNN.load(model_path)
    X, labels, train_id = read_split(data / "train", spatial=True)
    if train_id != checkpoint.train_id or not np.array_equal(sources, checkpoint.sources):
        raise ValueError("Dữ liệu khác kho mẫu đã lưu.")
    y = np.array(labels)
    rows = []
    for session in np.unique(sessions):
        train = sessions != session
        model = ManualKNN(checkpoint.k, spatial=True, limit=checkpoint.limit)
        model.fit(X[train], y[train], sources[train])
        for i in np.flatnonzero(~train):
            result = model.predict_image(paths[i])
            rows.append(dict(image=paths[i].relative_to(data).as_posix(), session=session,
                             actual=labels[i], knn=result["predicted"], status=result["status"],
                             reason=result["reason"], distance=result["nearest_distance"]))
    report = metrics([r["actual"] for r in rows], [r["knn"] for r in rows])
    automatic = [r for r in rows if r["status"] == "OK"]
    report.update(split="train", protocol="leave-one-session-out", sessions=len(set(sessions)),
                  n=len(rows), k=checkpoint.k, threshold=checkpoint.limit,
                  auto_count=len(automatic), coverage=len(automatic)/len(rows),
                  auto_errors=sum(r["actual"] != r["knn"] for r in automatic))
    results.mkdir(exist_ok=True, parents=True)
    write_csv(results / "knn_train_sessions.csv", rows)
    (results / "knn_train_sessions.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(check(Path("dataset"), Path("models/knn_v2.npz"), Path("results/v2")), indent=2))
