"""Nạp YOLO11Manual và suy luận ảnh đồ uống trong bộ nhớ."""

import math
import os
import sys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

AI_DIR = Path(__file__).resolve().parents[3]
ROOT = AI_DIR.parent
sys.path.insert(0, str(AI_DIR / "models"))
from yolo11_manual import YOLO11Manual

CLASS_NAMES = ("bac_xiu", "cafe_den", "tra_dao")
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_IMAGE_PIXELS = 24_000_000
WEBP_ORIENTATION = {
    2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_90,
}


@dataclass(frozen=True)
class Settings:
    model_path: Path
    device: torch.device
    image_size: int
    confidence_threshold: float
    max_file_size: int

    @classmethod
    def from_env(cls):
        model_path = Path(os.getenv("MODEL_PATH", "runs/yolo_lab/yolo11_manual/yolo11_manual.pth"))
        device_name = os.getenv("DEVICE", "auto")
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_name)
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("DEVICE phải là auto, cpu hoặc cuda")
        if device.type == "cuda" and (
            not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count())
        ):
            raise ValueError("Thiết bị CUDA không khả dụng")
        image_size = int(os.getenv("IMAGE_SIZE", "224"))
        threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.8"))
        file_limit = float(os.getenv("MAX_FILE_SIZE_MB", "5")) * 1024**2
        if image_size < 32 or image_size % 32:
            raise ValueError("IMAGE_SIZE phải là bội số dương của 32")
        if not 0 <= threshold <= 1:
            raise ValueError("CONFIDENCE_THRESHOLD phải từ 0 đến 1")
        if not math.isfinite(file_limit) or file_limit < 1:
            raise ValueError("MAX_FILE_SIZE_MB phải cho phép ít nhất một byte")
        return cls((ROOT / model_path).resolve(), device, image_size, threshold, int(file_limit))


class ImageInputError(ValueError):
    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


def decode_rgb(data):
    if not data:
        raise ImageInputError("File ảnh rỗng")
    try:
        with Image.open(BytesIO(data)) as image:
            image_format = image.format
            if image_format not in SUPPORTED_FORMATS:
                raise ImageInputError("Chỉ hỗ trợ ảnh JPEG, PNG hoặc WebP", 415)
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ImageInputError("Kích thước ảnh sau giải mã vượt giới hạn", 413)
            if getattr(image, "is_animated", False):
                raise ImageInputError("Chỉ hỗ trợ ảnh tĩnh", 415)
            orientation = image.getexif().get(274) if image_format == "WEBP" else None
            image.verify()
        # Một số decoder OpenCV chấp nhận JPEG bị cắt đoạn. Kiểm tra dữ liệu nén trước khi suy luận.
        with Image.open(BytesIO(data)) as image:
            image.load()
        flags = cv2.IMREAD_COLOR
        if image_format == "WEBP":
            flags |= cv2.IMREAD_IGNORE_ORIENTATION
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
        if bgr is None:
            raise ImageInputError("Không giải mã được ảnh")
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if orientation in WEBP_ORIENTATION:
            rgb = rgb.transpose(WEBP_ORIENTATION[orientation])
        return rgb
    except Image.DecompressionBombError as error:
        raise ImageInputError("Kích thước ảnh sau giải mã vượt giới hạn", 413) from error
    except (OSError, SyntaxError, EOFError, cv2.error) as error:
        raise ImageInputError("File không phải ảnh hợp lệ hoặc đã bị hỏng") from error


class Predictor:
    def __init__(self, settings):
        self.settings = settings
        if settings.model_path.suffix.lower() != ".pth" or not settings.model_path.is_file():
            raise ValueError("MODEL_PATH phải trỏ tới checkpoint Manual .pth có sẵn")
        self.model = YOLO11Manual.load_manual(settings.model_path, device=settings.device).float().eval()
        if self.model.names != dict(enumerate(CLASS_NAMES)) or self.model.num_classes != len(CLASS_NAMES):
            raise ValueError("Checkpoint không có class mapping đồ uống mong đợi")
        if self.model.image_size != settings.image_size:
            raise ValueError("IMAGE_SIZE không khớp cấu hình của checkpoint")
        # Cùng Resize cạnh ngắn, CenterCrop và thang RGB [0, 1] như classify_transforms trong evaluate_manual.py.
        self.transform = transforms.Compose([
            transforms.Resize(settings.image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(settings.image_size), transforms.ToTensor(),
            transforms.Normalize((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        ])
        self.warm_up()

    @torch.inference_mode()
    def warm_up(self):
        size = self.settings.image_size
        probe = torch.zeros((1, 3, size, size), device=self.settings.device)
        if not torch.isfinite(self.model(probe)).all().item():
            raise RuntimeError("Warm-up trả về logits không hữu hạn")

    @torch.inference_mode()
    def predict(self, data):
        device = self.settings.device
        batch = self.transform(decode_rgb(data)).unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        probabilities = self.model(batch).softmax(dim=1)[0]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (perf_counter() - start) * 1000
        if not torch.isfinite(probabilities).all().item():
            raise RuntimeError("Suy luận trả về xác suất không hữu hạn")
        class_id = int(probabilities.argmax().item())
        values = probabilities.tolist()
        confidence = values[class_id]
        return {
            "predicted_class": CLASS_NAMES[class_id], "class_id": class_id, "confidence": confidence,
            "probabilities": dict(zip(CLASS_NAMES, values)), "inference_time_ms": round(elapsed_ms, 3),
            "is_confident": confidence >= self.settings.confidence_threshold,
        }
