import base64
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.scanner import DrinkScanner, yolo_request


class ScannerTests(unittest.TestCase):
    def setUp(self):
        self.scanner = DrinkScanner.__new__(DrinkScanner)
        self.scanner.port = 8001
        self.scanner.detector = Mock()
        self.scanner.detector.detect.return_value = [(0, 0, 16, 32), (16, 0, 16, 32)]
        self.scanner.classify = Mock(side_effect=lambda crop: {
            "status": "REVIEW", "predicted": "bac_xiu" if crop.mean() else "ca_phe_den"
        })
        self.frame = np.zeros((32, 32, 3), np.uint8)
        self.frame[:, 16:] = 255

    @patch("src.scanner.yolo_request")
    def test_each_model_gets_the_same_cup(self, request):
        request.side_effect = [True, {"predicted_class": "cafe_den"}, {"predicted_class": "bac_xiu"}]
        cups = self.scanner.scan(self.frame)["cups"]
        self.assertEqual([c["knn"]["predicted"] for c in cups], ["ca_phe_den", "bac_xiu"])
        self.assertEqual([c["yolo"]["predicted_class"] for c in cups], ["cafe_den", "bac_xiu"])
        for i, cup in enumerate(cups):
            jpeg = base64.b64decode(cup["preview"])
            self.assertEqual(request.call_args_list[i + 1].args, (8001, jpeg))
            crop = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(crop, self.frame[:, i*16:(i+1)*16])

    @patch("src.scanner.yolo_request", return_value=None)
    def test_knn_name_remains_visible_when_uncertain_and_yolo_offline(self, request):
        cups = self.scanner.scan(self.frame)["cups"]
        request.assert_called_once_with(8001)
        self.assertIsNone(cups[0]["yolo"])
        self.assertEqual(cups[0]["knn"], {"status": "REVIEW", "predicted": "ca_phe_den"})

    @patch("src.scanner.yolo_request")
    def test_order_requires_one_cup(self, request):
        for count, reason in [(2, "multiple"), (0, "missing")]:
            self.scanner.detector.detect.return_value = [(0, 0, 16, 32)] * count
            result = self.scanner.order_prediction(self.frame)
            self.assertEqual(result["status"], "REVIEW")
            self.assertIsNone(result["predicted"])
            self.assertEqual(result["reason"], reason)
        request.assert_not_called()

    @patch("src.scanner.HTTPConnection")
    def test_yolo_protocol(self, connection):
        client = connection.return_value
        response = client.getresponse.return_value
        response.status = 200
        response.read.side_effect = [
            b'{"model_name":"YOLO11Manual","model_loaded":true}',
            b'{"predicted_class":"cafe_den","confidence":0.9,"is_confident":true}',
            b'{"predicted_class":"unknown","confidence":0.9,"is_confident":true}',
        ]
        self.assertTrue(yolo_request(8001))
        client.request.assert_called_once_with("GET", "/health")
        self.assertEqual(yolo_request(8001, b"pixels")["predicted_class"], "cafe_den")
        method, path, body, headers = client.request.call_args.args
        self.assertEqual((method, path), ("POST", "/predict"))
        self.assertIn("multipart/form-data", headers["Content-Type"])
        self.assertIn(b'name="file"', body)
        self.assertIn(b"pixels", body)
        self.assertIsNone(yolo_request(8001, b"pixels"))
