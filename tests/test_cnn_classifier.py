"""Offline checks. No network access or personal samples needed."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from src import cnn_classifier as cnn


class CNNTests(unittest.TestCase):
    def test_shape_and_dtype(self):
        x = cnn.prepare_face(np.zeros((41, 33, 3), np.uint8))
        self.assertEqual(tuple(x.shape), (1, 3, 380, 380))
        self.assertEqual(x.dtype, torch.float32)

    def test_red_channel_and_scaling(self):
        bgr = np.zeros((70, 70, 3), np.uint8)
        bgr[:, :, 2] = 255
        torch.testing.assert_close(cnn.prepare_face(bgr)[0, :, 100, 100],
                                   torch.tensor([.515/.229, -.456/.224, -.406/.225]))

    def test_empty(self):
        with self.assertRaises(ValueError):
            cnn.prepare_face(np.empty((0, 0, 3), np.uint8))

    def test_wrong_channels(self):
        with self.assertRaises(ValueError):
            cnn.prepare_face(np.zeros((12, 12), np.uint8))

    def test_positive_logit(self):
        s = cnn.interpret(torch.tensor([[2.]]))
        self.assertEqual(s.label, "Fake")
        self.assertAlmostEqual(s.fake, .88079708)
        self.assertAlmostEqual(s.fake + s.real, 1.)

    def test_negative_logit(self):
        self.assertEqual(cnn.interpret(torch.tensor([[-2.]])).label, "Real")

    def test_uncertainty(self):
        self.assertEqual(cnn.interpret(torch.zeros(1, 1)).label, "Inconclusive")

    def test_invalid_output(self):
        for value in (torch.zeros(1, 2), torch.tensor([[float("nan")]])):
            with self.assertRaises(ValueError):
                cnn.interpret(value)

    def test_bad_checksum(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.pt2"
            path.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                cnn.verify(path)

    def test_offline_missing(self):
        with TemporaryDirectory() as folder:
            with patch.object(cnn, "CACHE", Path(folder) / "absent.pt2"):
                with self.assertRaises(FileNotFoundError):
                    cnn.weights(offline=True)
