import unittest
from unittest.mock import Mock

import numpy as np
import torch

from src.face_detector import FaceDetector, square_crop


class FaceTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((100, 160, 3), dtype=np.uint8)
        self.detector = FaceDetector()

    def test_blank(self):
        self.assertEqual(self.detector.detect(self.image), [])

    def test_edge_padding(self):
        self.image[0, 0] = [7, 8, 9]
        crop = square_crop(self.image, (0, 0, 40, 30), 0.25)
        self.assertEqual(crop.shape, (60, 60, 3))
        np.testing.assert_array_equal(crop[0, 0], [7, 8, 9])

    def test_bottom_right(self):
        crop = square_crop(self.image, (140, 60, 20, 40), 0.25)
        self.assertEqual(crop.shape, (60, 60, 3))

    def test_invalid_box(self):
        with self.assertRaises(ValueError):
            square_crop(self.image, (150, 0, 20, 50))

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            self.detector.detect(self.image[:, :, 0])

    def test_multiple_inputs(self):
        self.detector.classifier = Mock()
        self.detector.classifier.detectMultiScale.return_value = [
            (95, 25, 40, 40), (10, 10, 40, 40)
        ]
        self.image[:, :80, 2] = 255
        results = list(self.detector.inputs(self.image, "cpu"))
        self.assertEqual([b[0] for b, t in results], [10, 95])
        for box, tensor in results:
            self.assertEqual(tuple(tensor.shape), (1, 3, 224, 224))
            self.assertTrue(torch.isfinite(tensor).all())
        self.assertGreater(results[0][1][0, 0].mean().item(), 1)
        self.assertLess(results[1][1][0, 0].mean().item(), -1)
