"""Kiểm thử độc lập, không đọc hoặc ghi bộ ảnh thật."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.experiment import evaluate, metrics, samples, train
from src.features import DIM, LABELS, extract
from src.knn import ManualKNN, euclidean_distances, nearest_vote


class TestKNN(unittest.TestCase):
    def test_euclidean(self):
        distances = euclidean_distances([[0, 0], [3, 4]], [0, 0])
        np.testing.assert_array_equal(distances, [0, 5])

    def test_manual_example_and_stable_boundary(self):
        X = [[1, 2], [2, 3], [5, 6], [6, 7], [7, 8]]
        y = ["ca_phe_den", "ca_phe_den", "tra_dao", "tra_dao", "tra_dao"]
        # B và E cùng cách sqrt(13). Chọn nhầm E sẽ cho 3/3 thay vì 2/3.
        self.assertEqual(nearest_vote(X, y, [5, 5], 3), ("tra_dao", 2 / 3, 1.0))

    def test_vote_tie_uses_total_distance_then_label(self):
        labels = ["z", "a", "a", "z"]
        self.assertEqual(nearest_vote([[1], [4], [6], [7]], labels, [0], 4)[0], "z")
        self.assertEqual(nearest_vote([[1], [3], [5], [7]], labels, [0], 4)[0], "a")

    def test_invalid_training_input(self):
        X = np.zeros((3, DIM))
        for k in (True, 0, -1, 1.5, 4):
            with self.subTest(k=k), self.assertRaises(ValueError):
                ManualKNN(k).fit(X, LABELS)
        for invalid, labels in [(X[:, :-1], LABELS), (X, LABELS[:2]), (X, ["?"] * 3),
                                (X[:0], []), (np.full_like(X, np.nan), LABELS)]:
            with self.assertRaises(ValueError):
                ManualKNN(1).fit(invalid, labels)

    def test_queries_and_training_copy(self):
        model = ManualKNN(1)
        x = np.zeros(DIM)
        with self.assertRaises(ValueError):
            model.predict_one(x)
        X = np.eye(3, DIM)
        model.fit(X, LABELS)
        query = X[2].copy()
        X[:] = 0
        for _ in range(2):
            self.assertEqual(model.predict_one(query), ("tra_dao", 1.0))
        for invalid in (x[:-1], np.full(DIM, np.inf)):
            with self.assertRaises(ValueError):
                model.predict_one(invalid)

    def test_metrics(self):
        a, b, c = LABELS
        report = metrics([a, a, b, b, c, c], [a, a, a, b, c, c])
        self.assertEqual(report["confusion_matrix"], [[2, 0, 0], [1, 1, 0], [0, 0, 2]])
        self.assertAlmostEqual(report["accuracy"], 5 / 6)
        self.assertAlmostEqual(report["macro_f1"], (0.8 + 2/3 + 1) / 3)
        self.assertEqual(metrics([a], [a])["per_class"][b]["f1"], 0)


class TestImages(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "dataset"
        self.model = self.root / "models/knn.npz"
        self.results = self.root / "results"

    def make_split(self, split):
        # Ba màu nhân tạo, chỉ để kiểm tra luồng xử lý.
        for i, label in enumerate(LABELS):
            folder = self.data / split / label
            folder.mkdir(parents=True)
            image = np.zeros((30 + i, 40, 3), dtype=np.uint8)
            image[:, :, i] = 255
            cv2.imencode(".png", image)[1].tofile(folder / "ảnh thử.png")

    def test_histogram_and_bgr_order(self):
        self.make_split("train")
        path = self.data / "train" / LABELS[0] / "ảnh thử.png"
        vector = extract(path)
        self.assertEqual(vector.shape, (50,))
        self.assertEqual(vector.dtype, np.float32)
        self.assertTrue(np.isfinite(vector).all() and (vector >= 0).all())
        # Xanh dương BGR có H=120, S=255, V=255.
        self.assertEqual(np.flatnonzero(vector).tolist(), [12, 33, 49])
        for part in np.split(vector, [18, 34]):
            self.assertAlmostEqual(part.sum(), 1)
        np.testing.assert_array_equal(extract(path), vector)

    def test_bad_images(self):
        for contents in (b"", b"bad image"):
            path = self.root / "bad.png"
            path.write_bytes(contents)
            with self.assertRaisesRegex(ValueError, "bad.png"):
                extract(path)

    def test_bad_folders(self):
        for name in LABELS:
            (self.data / name).mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "bac_xiu"):
            list(samples(self.data))
        (self.data / "unknown").mkdir()
        with self.assertRaisesRegex(ValueError, "unknown"):
            list(samples(self.data))

    def test_save_load_and_failed_save(self):
        X = np.eye(3, DIM)
        model = ManualKNN(1).fit(X, LABELS)
        model.save(self.model, "trial")
        with patch("numpy.savez_compressed", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                model.save(self.model, "trial2")
        restored = ManualKNN.load(self.model)
        for row in X:
            self.assertEqual(model.predict_one(row), restored.predict_one(row))

    def test_invalid_checkpoint(self):
        self.model.parent.mkdir()
        self.model.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            ManualKNN.load(self.model)
        for extra in ({}, {"config": "{}", "train_id": "trial"}):
            np.savez(self.model, X=np.eye(3, DIM), y=LABELS, k=1, **extra)
            with self.assertRaises(ValueError):
                ManualKNN.load(self.model)

    def test_train_predict_evaluate(self):
        self.make_split("train")
        self.make_split("val")
        # Tập test chưa tồn tại khi chọn K.
        info = train(self.data, self.model, self.results)
        self.assertEqual([row["k"] for row in info["validation"]], [1, 3])
        self.assertEqual(info["selected_k"], 1)
        self.make_split("test")
        report = evaluate(self.data, self.model, self.results)
        self.assertEqual(report["confusion_matrix"], np.eye(3, dtype=int).tolist())
        with (self.results / "knn_test.csv").open(encoding="utf-8") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 3)
