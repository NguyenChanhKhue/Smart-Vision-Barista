"""Dùng cùng quy trình trích đặc trưng cho ảnh mẫu và ảnh cần dự đoán."""

from pathlib import Path

import cv2
import numpy as np

LABELS = ("bac_xiu", "ca_phe_den", "tra_dao")
IMAGE_SIZE = (224, 224)
BINS = (18, 16, 16)
UPPER = (180, 256, 256)
DIM = sum(BINS)
# (trên, dưới, trái, phải), theo tỉ lệ khung hình.
REGIONS = ((.25, .85, .25, .75), (.50, .80, .30, .70))


def extract(path: str | Path, *, spatial=False) -> np.ndarray:
    """Đọc ảnh kể cả đường dẫn tiếng Việt."""
    data = np.fromfile(path, dtype=np.uint8)
    return extract_buffer(data, str(path), spatial=spatial)[0]


def extract_buffer(data: np.ndarray, name: str = "ảnh tải lên", *, spatial=False):
    """Dùng chung cho CLI và giao diện, không ghi ảnh tải lên ra đĩa."""
    try:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except cv2.error as exc:
        raise ValueError(f"Không giải mã được ảnh: {name}") from exc
    if image is None:
        raise ValueError(f"Ảnh rỗng hoặc không đọc được: {name}")

    resized = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    if spatial:
        # Căn bậc hai giúp giảm ảnh hưởng của các bin có quá nhiều pixel.
        vector = np.sqrt(np.concatenate([histogram(region(hsv, box)) for box in REGIONS]))
    else:
        vector = histogram(hsv)
    return vector, hsv, image.shape[:2]


def region(hsv, box):
    top, bottom, left, right = box
    height, width = hsv.shape[:2]
    return hsv[int(top*height):int(bottom*height), int(left*width):int(right*width)]


def histogram(hsv):
    parts = []
    for channel, (bins, upper) in enumerate(zip(BINS, UPPER)):
        histogram = cv2.calcHist([hsv], [channel], None, [bins], [0, upper]).ravel()
        # Mỗi kênh có tổng bằng 1, do đó vector ghép có tổng bằng 3.
        parts.append(histogram / histogram.sum())
    return np.concatenate(parts).astype(np.float32)


def quality_issue(hsv, shape):
    """Bộ lọc sơ bộ cho demo một ly, không đếm hay phát hiện vật thể."""
    if min(shape) < 128:
        return "small"
    brightness = region(hsv, REGIONS[0])[:, :, 2]
    if brightness.mean() < 18 or brightness.mean() > 242:
        return "exposure"
    if cv2.Laplacian(brightness, cv2.CV_32F).var() < 35:
        return "blur"
    return None
