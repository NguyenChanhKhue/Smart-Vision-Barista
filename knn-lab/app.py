"""Quầy demo và giao diện phân tích KNN."""

import argparse
import base64
import hashlib
import ipaddress
import math
import os
import socket
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "32000000")

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file, send_from_directory

from src.experiment import read_split, samples
from src.features import DIM, LABELS
from src.knn import ManualKNN
from src.orders import decision, register_orders
from src.scanner import DrinkScanner

ROOT = Path(__file__).resolve().parent
NAMES = dict(zip(LABELS, ("Bạc xỉu", "Cà phê đen", "Trà đào")))
MAX_BYTES = 12 * 1024 * 1024


def fail(message, code):
    response = jsonify(error=message)
    response.status_code = code
    abort(response)


def create_app(host="127.0.0.1", database=None):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=MAX_BYTES, TRUSTED_HOSTS=["127.0.0.1", "localhost", host])
    path = ROOT / "models/knn_v2.npz"
    if not path.exists():
        path = ROOT / "models/knn.npz"
    model = ManualKNN.load(path)
    train = ROOT / "dataset/train"
    _, labels, train_id = read_split(train, spatial=model.spatial)
    if train_id != model.train_id:
        raise ValueError("Tập train đã thay đổi. Kiểm tra dữ liệu và checkpoint trước khi chạy.")
    photos = [path for path, _ in samples(train)]
    examples = {}
    for image, label in samples(ROOT / "dataset/val"):
        examples.setdefault(label, image)

    scanner = None
    if model.spatial and (ROOT / "models/nanodet.onnx").is_file():
        cv2.setNumThreads(3)
        scanner = DrinkScanner(ROOT, int(os.getenv("YOLO_PORT", "8001")))
    ui = ROOT / "static/vision-ui"

    @app.get("/")
    def home():
        if scanner and (ui / "vision.html").is_file():
            return send_from_directory(ui, "vision.html")
        return lab()

    @app.get("/vision-ui/<path:name>")
    def assets(name):
        return send_from_directory(ui, name)

    @app.get("/lab")
    def lab():
        return render_template("index.html", names=NAMES, k=model.k, model=model,
                               counts={key: labels.count(key) for key in NAMES})

    @app.get("/vision/sample/<label>")
    @app.get("/sample/<label>")
    def sample(label):
        if label not in examples:
            abort(404)
        return send_file(examples[label])

    @app.get("/vision/neighbor/<int:index>")
    @app.get("/neighbor/<int:index>")
    def neighbor(index):
        if index >= len(photos):
            abort(404)
        return send_file(photos[index])

    @app.errorhandler(413)
    def oversized(_):
        return jsonify(error="Ảnh vượt quá 12 MB. Hãy chọn ảnh nhỏ hơn."), 413

    def upload():
        file = request.files.get("file") if request.mimetype == "multipart/form-data" else None
        mime = file.mimetype if file is not None else request.mimetype
        if mime not in ("image/png", "image/jpeg", "image/webp"):
            fail("Chọn ảnh JPG, PNG hoặc WebP.", 415)
        data = file.read() if file is not None else request.get_data(cache=False)
        if not data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")) and not (
                data.startswith(b"RIFF") and data[8:12] == b"WEBP"):
            fail("Định dạng ảnh không hợp lệ.", 400)
        return np.frombuffer(data, dtype=np.uint8)

    def decode():
        try:
            image = cv2.imdecode(upload(), cv2.IMREAD_COLOR)
        except cv2.error:
            image = None
        if image is None:
            fail("Không đọc được ảnh. Hãy thử ảnh khác hoặc giảm độ phân giải.", 400)
        return image

    @app.post("/vision/scan")
    def scan():
        if scanner is None:
            fail("Chưa nạp mô hình định vị ly.", 503)
        return jsonify(scanner.scan(decode()))

    def classify(limit=None):
        try:
            return model.analyze(upload(), limit=limit)
        except (cv2.error, ValueError):
            fail("Không đọc được ảnh. Hãy thử ảnh khác hoặc giảm độ phân giải.", 400)

    if model.spatial:
        def check_order():
            return scanner.order_prediction(decode()) if scanner else classify()[0]

        checkpoint = scanner.checkpoint if scanner else hashlib.sha256(path.read_bytes()).hexdigest()
        register_orders(app, database or ROOT / "instance/orders.sqlite3", NAMES, check_order, checkpoint)

    @app.post("/analyze")
    def analyze():
        expected = request.args.get("expected")
        if expected is None and scanner:
            return scan()
        if expected not in NAMES:
            fail("Hãy chọn một trong ba món.", 400)
        raw_limit = request.args.get("limit", "")
        try:
            threshold = float(raw_limit) if raw_limit else None
            if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
                raise ValueError
        except ValueError:
            fail("Ngưỡng khoảng cách không hợp lệ.", 400)
        result, feature, hsv, (height, width) = classify(threshold)
        nearest = model.neighbors(feature, max(5, model.k))
        histogram = feature[:DIM] ** 2 if model.spatial else feature
        preview = cv2.imencode(".png", cv2.cvtColor(hsv, cv2.COLOR_RGB2BGR))[1]
        return jsonify(
            **result, expected=expected, decision=decision(result, expected),
            neighbors=nearest, width=width, height=height,
            hsv=base64.b64encode(preview).decode("ascii"), histogram=histogram.tolist(),
        )

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5055)
    network = parser.add_mutually_exclusive_group()
    network.add_argument("--host", default="127.0.0.1", help="IPv4 của máy tính trong Wi-Fi")
    network.add_argument("--lan", action="store_true", help="Tìm IPv4 nội bộ để mở trên điện thoại")
    args = parser.parse_args()
    if args.lan:
        hosts = {ipaddress.IPv4Address(ip) for ip in socket.gethostbyname_ex(socket.gethostname())[2]}
        candidates = [ip for ip in hosts if ip.is_private and not ip.is_loopback and not ip.is_link_local]
        if len(candidates) != 1:
            parser.error("Dùng --host với IPv4 Wi-Fi (ipconfig). Các IP tìm thấy: " +
                         ", ".join(map(str, candidates)))
        address = candidates[0]
    else:
        address = ipaddress.IPv4Address(args.host)
    if not address.is_private or address.is_unspecified:
        parser.error("Dùng địa chỉ IPv4 riêng của máy trong mạng nội bộ.")
    if not (ROOT / "models/knn_v2.npz").exists():
        parser.error("Chạy python knn.py train trước để tạo KNN V2.")
    print(f"Barista Vision: http://{address}:{args.port}/")
    create_app(str(address)).run(host=str(address), port=args.port, debug=False)
