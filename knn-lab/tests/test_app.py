"""Kiểm tra giao diện Flask trên bộ ảnh tạm, không yêu cầu ảnh chụp thật."""

from collections import Counter
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app import create_app
from src.experiment import read_split
from src.features import LABELS, extract
from src.knn import ManualKNN


class TestLabUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        for split in ("train", "val"):
            for i, label in enumerate(LABELS):
                folder = root / "dataset" / split / label
                folder.mkdir(parents=True)
                image = np.zeros((40, 60, 3), np.uint8)
                image[:, :, i] = 255
                cv2.imencode(".jpg", image)[1].tofile(folder / "image.jpg")
        X, y, train_id = read_split(root / "dataset/train")
        cls.model = ManualKNN(1).fit(X, y)
        cls.model.save(root / "models/knn.npz", train_id)
        cls.image = root / "dataset/val/bac_xiu/image.jpg"
        with patch("app.ROOT", root):
            cls.client = create_app().test_client()

    def predict(self, query, data=None):
        return self.client.post("/analyze?" + query, content_type="image/jpeg",
                                data=self.image.read_bytes() if data is None else data)

    def test_page_and_icons(self):
        page = self.client.get("/").get_data(as_text=True)
        ids = Counter(re.findall(r'\bid="(.*?)"', page))
        self.assertIn('settings', ids)
        self.assertTrue(all(n == 1 for n in ids.values()))
        for ref in re.findall(r'<use href="#(.*?)"', page):
            self.assertIn(ref, ids)

    def test_prediction_matches_cli_and_neighbors(self):
        result = self.predict("expected=bac_xiu").get_json()
        self.assertEqual(result["decision"], "MATCH")
        self.assertEqual((result["predicted"], result["score"]),
                         self.model.predict_one(extract(self.image)))
        self.assertEqual(result["neighbors"][0]["label"], result["predicted"])
        self.assertEqual(result["neighbors"][0]["distance"], result["nearest_distance"])
        self.assertEqual(len(result["histogram"]), 50)
        self.assertEqual((result["width"], result["height"]), (60, 40))
        with self.client.get("/neighbor/0") as neighbor:
            self.assertEqual(neighbor.data, self.image.read_bytes())
        self.assertEqual(self.client.get("/neighbor/99").status_code, 404)

    def test_expected_label_does_not_change_prediction(self):
        result = self.predict("expected=tra_dao").get_json()
        self.assertEqual(result["decision"], "MISMATCH")
        self.assertEqual(result["predicted"], "bac_xiu")

    def test_review_uses_explicit_limit(self):
        white = cv2.imencode(".png", np.full((8, 8, 3), 255, np.uint8))[1].tobytes()
        response = self.client.post("/analyze?expected=bac_xiu&limit=0.05",
                                    content_type="image/png", data=white)
        self.assertEqual(response.get_json()["decision"], "REVIEW")
        self.assertEqual(self.predict("expected=bac_xiu&limit=0").get_json()["decision"], "MATCH")

    def test_invalid_inputs(self):
        for query in ("expected=milk", "expected=bac_xiu&limit=nan", "expected=tra_dao&limit=-1"):
            self.assertEqual(self.predict(query).status_code, 400)
        self.assertEqual(self.predict("expected=bac_xiu", b"invalid").status_code, 400)
        self.assertEqual(self.client.post("/analyze?expected=bac_xiu", data=b"x").status_code, 415)
        self.assertEqual(self.predict("expected=bac_xiu", b"x" * (12*1024*1024+1)).status_code, 413)
