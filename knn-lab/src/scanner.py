"""Định vị trước, phân loại độc lập từng ly bằng KNN và API YOLO11Manual."""

import base64
import hashlib
import json
from http.client import HTTPConnection, HTTPException
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np

from .cups import CupDetector
from .experiment import samples, group_ids, verify_manifest
from .features import IMAGE_SIZE, quality_issue
from .knn import rank_sources, vote

CLASSES = {"bac_xiu": "bac_xiu", "ca_phe_den": "cafe_den", "tra_dao": "tra_dao"}
VERSION = "knn-cup-v3"


def describe(image):
    """Đặc trưng màu ở đáy và chênh lệch với phía trên ly, 2 × 3 × 5 giá trị."""
    bgr = cv2.resize(image, IMAGE_SIZE)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    colors = np.dstack((bgr, hsv[:, :, 1:]))
    upper, lower = [np.percentile(colors[a:b, 62:162], [20, 50, 80], axis=(0, 1))
                    for a, b in ((40, 110), (158, 196))]
    return np.stack([lower, lower - upper]).ravel() / 255, hsv


def yolo_request(port, image=None):
    """API nội bộ của nhánh chanhkhue. Ảnh chỉ gửi đến dịch vụ trên cùng máy."""
    conn = HTTPConnection("127.0.0.1", port, timeout=4 if image is not None else .45)
    try:
        if image is None:
            conn.request("GET", "/health")
        else:
            boundary = uuid4().hex
            header = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                      'filename="cup.jpg"\r\nContent-Type: image/jpeg\r\n\r\n')
            body = header.encode() + image + f'\r\n--{boundary}--\r\n'.encode()
            conn.request("POST", "/predict", body,
                         {"Content-Type": "multipart/form-data; boundary=" + boundary})
        response = conn.getresponse()
        if response.status != 200:
            return None
        data = json.loads(response.read(16384))
        if image is None:
            return data.get("model_name") == "YOLO11Manual" and data.get("model_loaded") is True
        if (data["predicted_class"] in CLASSES.values() and 0 <= data["confidence"] <= 1
                and isinstance(data["is_confident"], bool)):
            return {key: data[key] for key in ("predicted_class", "confidence", "is_confident")}
    except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError):
        return None
    finally:
        conn.close()


class DrinkScanner:
    def __init__(self, root, port=8001):
        self.detector = CupDetector(root / "models/nanodet.onnx")
        self.port = port
        data = root / "dataset"
        manifest = verify_manifest(data, ("train", "val"))
        self.sources = np.array(group_ids(data, "train", manifest))
        self.k = min(3, len(set(self.sources)))
        # Bộ ảnh train gồm các ly đã được căn giữa. Không thêm ảnh người dùng vào kho.
        train = list(samples(data / "train"))
        self.labels = np.array([label for _, label in train])
        self.X = np.stack([self.read_feature(path) for path, _ in train])
        distances = []
        for path, _ in samples(data / "val"):
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            boxes = self.detector.detect(image)
            if len(boxes) == 1:
                x,y,w,h = boxes[0]
                feature, _ = describe(image[y:y+h, x:x+w])
                distances.append(rank_sources(self.X, feature)[0].min())
        if not distances:
            raise ValueError("Không phát hiện được ly đơn để đặt ngưỡng validation.")
        self.limit = float(np.percentile(distances, 95))
        digest = hashlib.sha256((root / "models/nanodet.onnx").read_bytes())
        for array in (self.X, self.labels, self.sources, np.asarray(self.limit)):
            digest.update(array.tobytes())
        self.checkpoint = digest.hexdigest()

    @staticmethod
    def read_feature(path):
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        return describe(image)[0]

    def classify(self, crop):
        start = perf_counter()
        feature, hsv = describe(crop)
        distances, order = rank_sources(self.X, feature, self.sources)
        label, ratio, distance = vote(self.labels, distances, order[:self.k])
        reason = quality_issue(hsv, crop.shape[:2])
        if not reason and distance > self.limit:
            reason = "distance"
        if not reason and ratio < 1:
            reason = "vote"
        return dict(model="knn", version=VERSION, predicted=label, predicted_class=CLASSES[label],
                    k=self.k, score=ratio, score_type="vote_ratio", nearest_distance=distance,
                    threshold=self.limit, status="REVIEW" if reason else "OK", reason=reason,
                    latency_ms=(perf_counter()-start)*1000,
                    neighbors=[dict(index=int(i), label=str(self.labels[i]), distance=float(distances[i]))
                               for i in order[:self.k]])

    def scan(self, image, *, compare=True):
        start = perf_counter()
        boxes = self.detector.detect(image)
        ready = bool(compare and boxes and yolo_request(self.port))
        cups = []
        for x, y, w, h in boxes:
            crop = image[y:y+h, x:x+w]
            knn = self.classify(crop)
            item = dict(box=[x,y,w,h], knn=knn)
            if compare:
                if max(w,h) > 720:
                    factor = 720 / max(w,h)
                    crop = cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
                jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
                item["preview"] = base64.b64encode(jpeg).decode("ascii")
                item["yolo"] = yolo_request(self.port, jpeg) if ready else None
                ready = ready and item["yolo"] is not None
            cups.append(item)
        return dict(cups=cups, width=image.shape[1], height=image.shape[0],
                    elapsed_ms=(perf_counter()-start)*1000)

    def order_prediction(self, image):
        result = self.scan(image, compare=False)
        cups = result["cups"]
        if len(cups) == 1:
            return cups[0]["knn"]
        return dict(status="REVIEW", predicted=None, reason="multiple" if cups else "missing",
                    cup_count=len(cups), version=VERSION, latency_ms=result["elapsed_ms"])
