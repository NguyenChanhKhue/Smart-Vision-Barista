"""KNN tự cài đặt bằng NumPy. Mỗi hàng của X là một mẫu huấn luyện."""

import json
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from .features import BINS, DIM, IMAGE_SIZE, LABELS, REGIONS, UPPER, extract_buffer, quality_issue

CONFIG = {
    "version": "hsv-v1", "labels": list(LABELS), "dimension": DIM,
    "size": list(IMAGE_SIZE), "bins": list(BINS), "upper": list(UPPER),
    "normalization": "L1-per-channel", "roi": "full-input",
}
SPATIAL = {
    **CONFIG, "version": "hsv-v2", "dimension": DIM * len(REGIONS),
    "normalization": "sqrt-L1-per-channel", "roi": [list(box) for box in REGIONS],
    "neighbors": "one-per-source", "min_vote": 1.0,
}


def euclidean_distances(X: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Tính căn tổng bình phương chênh lệch theo từng hàng."""
    diff = np.asarray(X, dtype=np.float64) - np.asarray(x, dtype=np.float64)
    return np.sqrt(np.sum(diff ** 2, axis=1))


def rank_sources(X, x, sources=None):
    """Giữ biến thể gần nhất của từng nguồn theo thứ tự khoảng cách."""
    distances = euclidean_distances(X, x)
    indices = np.argsort(distances, kind="stable")
    if sources is not None:
        _, first = np.unique(sources[indices], return_index=True)
        indices = indices[np.sort(first)]
    return distances, indices


def nearest_vote(X, y, x, k):
    """Bỏ phiếu trên dữ liệu đã kiểm tra. Dùng được cả cho ví dụ 2 chiều."""
    distances = euclidean_distances(X, x)
    # Nếu bằng nhau ở ranh giới K, giữ thứ tự mẫu đầu vào.
    indices = np.argsort(distances, kind="stable")[:k]
    return vote(y, distances, indices)


def vote(y, distances, indices):
    votes = {}
    totals = {}
    for index in indices:
        label = str(y[index])
        votes[label] = votes.get(label, 0) + 1
        totals[label] = totals.get(label, 0.0) + distances[index]

    # Nhiều phiếu hơn, rồi tổng khoảng cách nhỏ hơn, rồi thứ tự từ điển.
    winner = min(votes, key=lambda label: (-votes[label], totals[label], label))
    return winner, votes[winner] / len(indices), float(distances[indices[0]])


class ManualKNN:
    """Lưu các vector HSV, không tối ưu trọng số."""

    def __init__(self, k: int = 3, *, spatial=False, limit=None):
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
            raise ValueError("K phải là số nguyên dương.")
        self._k = int(k)
        self.spatial = spatial
        self.config = SPATIAL if spatial else CONFIG
        self.dimension = self.config["dimension"]
        self.limit = limit
        self._X = None
        self._y = None

    @property
    def k(self):
        return self._k

    def fit(self, X, y, sources=None):
        """Kiểm tra và sao chép kho mẫu để tránh bị sửa từ bên ngoài."""
        X = np.array(X, dtype=np.float32, copy=True)
        y = np.array(y, copy=True)
        if X.ndim != 2 or X.shape[1] != self.dimension or len(X) == 0:
            raise ValueError(f"X phải có dạng (N, {self.dimension}) với N > 0.")
        if not np.isfinite(X).all():
            raise ValueError("Kho mẫu chứa NaN hoặc vô cực.")
        if y.shape != (len(X),) or y.dtype.kind != "U" or not np.isin(y, LABELS).all():
            raise ValueError(f"Mỗi mẫu cần một nhãn thuộc {LABELS}.")
        if self.k > len(X):
            raise ValueError("K vượt quá số mẫu huấn luyện.")
        if self.spatial:
            groups = np.array(sources, copy=True)
            if groups.shape != y.shape or groups.dtype.kind != "U" or (groups == "").any():
                raise ValueError("Mỗi ảnh cần một mã nguồn.")
            if len(set(groups)) < self.k:
                raise ValueError("K vượt quá số nguồn ảnh huấn luyện.")
            if len(set(zip(groups, y))) != len(set(groups)):
                raise ValueError("Một nguồn ảnh có nhiều nhãn.")
            self.sources = groups
        self._X, self._y = X, y
        return self

    def _check_fitted(self):
        if self._X is None:
            raise ValueError("Chưa có kho mẫu. Hãy gọi fit hoặc load trước.")

    def _rank(self, x):
        self._check_fitted()
        x = np.asarray(x, dtype=np.float32)
        if x.shape != (self.dimension,) or not np.isfinite(x).all():
            raise ValueError(f"Cần một vector gồm {self.dimension} số hữu hạn.")
        return rank_sources(self._X, x, self.sources if self.spatial else None)

    def predict_vector(self, x):
        distances, indices = self._rank(x)
        return vote(self._y, distances, indices[:self.k])

    def predict_one(self, x):
        """Trả nhãn và tỷ lệ phiếu của nhãn thắng."""
        label, ratio, _ = self.predict_vector(x)
        return label, ratio

    def neighbors(self, x, limit=5):
        """Xếp hạng mẫu để minh họa. Chỉ K mẫu đầu tham gia bỏ phiếu."""
        distances, indices = self._rank(x)
        return [
            {"index": int(i), "label": str(self._y[i]), "distance": float(distances[i])}
            for i in indices[:limit]
        ]

    def predict_image(self, path):
        """Đo cả thời gian đọc ảnh và trích đặc trưng, không tính nạp mô hình."""
        start = perf_counter()
        data = np.fromfile(path, dtype=np.uint8)
        return self.analyze(data, started=start, name=str(path))[0]

    def analyze(self, data, *, started=None, name="ảnh tải lên", limit=None):
        start = started if started is not None else perf_counter()
        feature, hsv, shape = extract_buffer(data, name, spatial=self.spatial)
        label, ratio, distance = self.predict_vector(feature)
        threshold = self.limit if limit is None else limit
        reason = quality_issue(hsv, shape) if self.spatial else None
        if reason is None and threshold is not None and distance > threshold:
            reason = "distance"
        if reason is None and ratio < self.config.get("min_vote", 0):
            reason = "vote"
        result = {
            "model": "knn_hsv", "version": self.config["version"],
            "status": "REVIEW" if reason else "OK", "predicted": label,
            "reason": reason, "threshold": threshold, "score_type": "vote_ratio",
            "score": ratio, "k": self.k, "nearest_distance": distance,
            "latency_ms": (perf_counter() - start) * 1000,
        }
        return result, feature, hsv, shape

    def save(self, path, train_id: str):
        """Ghi tệp tạm cùng thư mục rồi thay thế khi đã ghi thành công."""
        self._check_fitted()
        if not isinstance(train_id, str) or not train_id.strip():
            raise ValueError("Thiếu mã nhận diện tập train.")
        extra = {}
        if self.spatial:
            if self.limit is None or not np.isfinite(self.limit) or self.limit < 0:
                raise ValueError("Thiếu ngưỡng khoảng cách hợp lệ.")
            extra = dict(sources=self.sources, limit=self.limit)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with temp:
                np.savez_compressed(temp, X=self._X, y=self._y, k=self.k,
                                    config=json.dumps(self.config), train_id=train_id, **extra)
            Path(temp.name).replace(path)
        finally:
            Path(temp.name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        """Kiểm tra cấu hình và dữ liệu trước khi sử dụng lại kho mẫu."""
        try:
            data = np.load(path, allow_pickle=False)
            if not isinstance(data, np.lib.npyio.NpzFile):
                raise ValueError("Cần tệp .npz.")
            with data:
                config = json.loads(data["config"].item())
                if config not in (CONFIG, SPATIAL):
                    raise ValueError("Phiên bản đặc trưng không tương thích.")
                spatial = config == SPATIAL
                keys = {"X", "y", "k", "config", "train_id"}
                if set(data.files) != (keys | {"sources", "limit"} if spatial else keys):
                    raise ValueError("Sai cấu trúc kho mẫu.")
                limit = data["limit"].item() if spatial else None
                if spatial and (not np.isfinite(limit) or limit < 0):
                    raise ValueError("Ngưỡng khoảng cách không hợp lệ.")
                train_id = data["train_id"].item()
                if not isinstance(train_id, str) or not train_id.strip():
                    raise ValueError("Thiếu mã nhận diện tập train.")
                model = cls(data["k"].item(), spatial=spatial, limit=limit)
                model.fit(data["X"], data["y"], data["sources"] if spatial else None)
                model.train_id = train_id
                return model
        except (ValueError, TypeError, BadZipFile, EOFError, KeyError) as exc:
            raise ValueError(f"Kho mẫu không hợp lệ: {path} ({exc})") from exc
