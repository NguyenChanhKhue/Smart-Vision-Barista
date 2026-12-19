"""Kiểm thử KNN V2 và quầy bằng ảnh sinh trong bộ nhớ."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app import create_app
from compare import compare
from src.experiment import train, verify_manifest, write_csv
from src.features import LABELS, extract_buffer, quality_issue
from src.knn import ManualKNN


def frame(channel):
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    image[:, :, channel] = 160
    image[::4, :, channel] = 100
    return cv2.imencode(".png", image)[1]


class TestV2(unittest.TestCase):
    def test_regions(self):
        data = frame(1)
        x = extract_buffer(data, spatial=True)[0]
        self.assertEqual(x.shape, (100,))
        for region in np.split(x, 2):
            for channel in np.split(region, [18, 34]):
                self.assertAlmostEqual(float((channel ** 2).sum()), 1, places=6)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        image[:, :40] = 255
        y = extract_buffer(cv2.imencode(".png", image)[1], spatial=True)[0]
        np.testing.assert_array_equal(x, y)

    def test_one_vote_per_source(self):
        a, b, _ = LABELS
        X = np.zeros((5, 100))
        X[:, 0] = np.arange(5)
        model = ManualKNN(3, spatial=True).fit(X, [a,a,a,b,b], ["x","x","x","y","z"])
        self.assertEqual(model.predict_one(X[0]), (b, 2/3))
        self.assertEqual([n["index"] for n in model.neighbors(X[0])], [0,3,4])
        with self.assertRaises(ValueError):
            model.fit(X, [a,a,b,b,b], ["x","x","x","y","z"])
        with self.assertRaises(ValueError):
            model.fit(X, [a,a,a,b,b], ["x","x","x","y","y"])

    def test_quality(self):
        image = np.zeros((224,224,3), dtype=np.uint8)
        self.assertEqual(quality_issue(image, (100, 200)), "small")
        self.assertEqual(quality_issue(image, (200, 200)), "exposure")
        image[:, :, 2] = 120
        self.assertEqual(quality_issue(image, (200, 200)), "blur")

    def test_same_session_across_splits(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            write_csv(root / "manifest.csv", [
                dict(image="a", session_id="s", split="train"),
                dict(image="b", session_id="s", split="val"),
            ])
            with self.assertRaisesRegex(ValueError, "session_id"):
                verify_manifest(root / "dataset", ("train","val"))

    def test_comparison(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            knn, yolo = root / "k.csv", root / "y.csv"
            write_csv(knn, [dict(image="val/"+x, actual=x, knn=x, knn_vote=1, knn_ms=2)
                            for x in LABELS])
            rows = [dict(image="dataset/val/"+x, actual=x, yolo=LABELS[0], yolo_score=.8, yolo_ms=3)
                    for x in reversed(LABELS)]
            write_csv(yolo, rows)
            report = compare(knn, yolo, "val", root)
            self.assertEqual(report["knn"]["accuracy"], 1)
            self.assertEqual(report["yolo"]["accuracy"], 1/3)
            for invalid in (rows[1:], rows+rows[:1], [dict(rows[0], actual=LABELS[0]), *rows[1:]]):
                write_csv(yolo, invalid)
                with self.assertRaises(ValueError):
                    compare(knn, yolo, "val", root)


class TestOrders(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        data = root / "dataset"
        self.frames = [frame(i) for i in range(3)]
        for i, label in enumerate(LABELS):
            for split in ("train", "val"):
                folder = data / split / label
                folder.mkdir(parents=True)
                for n in range(3 if split == "train" else 1):
                    self.frames[i].tofile(folder / f"{split}-{n}.png")
        path = root / "models/knn_v2.npz"
        train(data, path, root / "results")
        self.model = ManualKNN.load(path)
        self.assertEqual((self.model.k, self.model.limit), (3, 0))
        with patch("app.ROOT", root):
            self.client = create_app("192.168.1.5").test_client()
        self.url = "/api/orders"
        self.cup = self.url + "/1/cups/"

    def send(self, cup, data):
        return self.client.post(self.cup + str(cup) + "?expected=tra_dao&limit=99",
                                data=data.tobytes(), content_type="image/png")

    def test_retry_and_complete(self):
        a,b,c = LABELS
        self.client.post(self.url, json={"items":[a,b]})
        self.assertEqual(self.send(2, self.frames[1]).status_code, 409)
        self.assertEqual(self.send(1, self.frames[2]).json["decision"], "MISMATCH")
        dark = cv2.imencode(".png", np.zeros((224,224,3),np.uint8))[1]
        self.assertEqual(self.send(1, dark).json["decision"], "REVIEW")
        changed = cv2.imdecode(self.frames[0], cv2.IMREAD_COLOR)
        changed[70:145] = 220
        self.assertEqual(self.send(1, cv2.imencode(".png", changed)[1]).json["reason"], "distance")
        first = self.send(1, self.frames[0]).json
        self.assertEqual((first["decision"], first["ready"]), ("MATCH", False))
        self.assertEqual(self.send(1, self.frames[0]).status_code, 409)
        self.assertTrue(self.send(2, self.frames[1]).json["ready"])
        self.assertEqual(self.send(2, self.frames[1]).status_code, 409)
        history = self.client.get(self.url).json
        self.assertEqual(history["orders"][0]["completed"], 2)
        self.assertEqual(len(history["attempts"]), 5)
        self.assertEqual(history["attempts"][-1]["expected"], a)

    def test_fail_closed(self):
        for items in ([], ["milk"], [LABELS[0]]*21, [{}]):
            self.assertEqual(self.client.post(self.url, json={"items":items}).status_code, 400)
        self.assertEqual(self.send(1, self.frames[0]).status_code, 404)
        self.client.post(self.url, json={"items":[LABELS[0]]})
        self.assertEqual(self.send(1, np.zeros(2)).status_code, 400)
        self.assertEqual(self.client.get(self.url).json["orders"][0]["completed"], 0)
        self.assertEqual(self.client.get("/orders", base_url="http://192.168.1.5:5055").status_code, 200)
        self.assertEqual(self.client.get("/orders", base_url="http://other.test").status_code, 400)

    def test_split_votes(self):
        with patch.object(ManualKNN, "predict_vector", return_value=(LABELS[0], 2/3, 0)):
            self.assertEqual(self.model.analyze(self.frames[0])[0]["reason"], "vote")
