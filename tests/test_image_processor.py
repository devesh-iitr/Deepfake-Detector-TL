"""
Automated tests for the image preprocessing module.
"""

import unittest
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from src.image_processor import (
    load_image,
    validate_image,
    preprocess_image,
    process_file
)


class TestImageProcessor(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)

        self.image = rng.integers(
            0, 256,
            size=(480, 640, 3),
            dtype=np.uint8
        )

    def test_valid_image(self):
        validate_image(self.image)

    def test_invalid_input_type(self):
        with self.assertRaises(TypeError):
            validate_image("invalid input")

    def test_empty_image(self):
        image = np.empty((0, 0, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            validate_image(image)

    def test_grayscale_image(self):
        image = np.zeros((224, 224), dtype=np.uint8)

        with self.assertRaises(ValueError):
            validate_image(image)

    def test_four_channel_image(self):
        image = np.zeros((224, 224, 4), dtype=np.uint8)

        with self.assertRaises(ValueError):
            validate_image(image)

    def test_invalid_dtype(self):
        image = np.zeros((224, 224, 3), dtype=np.float32)

        with self.assertRaises(TypeError):
            validate_image(image)

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.jpg"

            with self.assertRaises(FileNotFoundError):
                load_image(path)

    def test_corrupted_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupted.jpg"
            path.write_bytes(b"Invalid image data")

            with self.assertRaises(ValueError):
                load_image(path)

    def test_output_shape(self):
        tensor = preprocess_image(self.image, device="cpu")

        self.assertEqual(
            tuple(tensor.shape),
            (1, 3, 224, 224)
        )

    def test_tensor_dtype(self):
        tensor = preprocess_image(self.image, device="cpu")

        self.assertEqual(tensor.dtype, torch.float32)

    def test_cpu_processing(self):
        tensor = preprocess_image(self.image, device="cpu")

        self.assertEqual(tensor.device.type, "cpu")

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA is unavailable"
    )
    def test_gpu_processing(self):
        tensor = preprocess_image(self.image, device="cuda")

        self.assertEqual(tensor.device.type, "cuda")

    def test_finite_values(self):
        tensor = preprocess_image(self.image, device="cpu")

        self.assertTrue(
            torch.isfinite(tensor).all().item()
        )

    def test_small_image(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)

        tensor = preprocess_image(image, device="cpu")

        self.assertEqual(
            tuple(tensor.shape),
            (1, 3, 224, 224)
        )

    def test_large_image(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)

        tensor = preprocess_image(image, device="cpu")

        self.assertEqual(
            tuple(tensor.shape),
            (1, 3, 224, 224)
        )

    def test_colour_conversion(self):
        image = np.zeros((224, 224, 3), dtype=np.uint8)

        # Pure red in OpenCV BGR format
        image[:, :, 2] = 255

        tensor = preprocess_image(image, device="cpu")

        expected = torch.tensor([
            (1.0 - 0.485) / 0.229,
            (0.0 - 0.456) / 0.224,
            (0.0 - 0.406) / 0.225
        ])

        torch.testing.assert_close(
            tensor[0, :, 0, 0],
            expected,
            atol=1e-5,
            rtol=1e-5
        )

    def test_complete_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"

            self.assertTrue(
                cv2.imwrite(str(path), self.image)
            )

            tensor = process_file(path, device="cpu")

            expected = preprocess_image(
                self.image,
                device="cpu"
            )

            torch.testing.assert_close(tensor, expected)

    def test_input_preservation(self):
        original = self.image.copy()

        preprocess_image(self.image, device="cpu")

        np.testing.assert_array_equal(
            self.image,
            original
        )

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA is unavailable"
    )
    def test_cpu_gpu_consistency(self):
        cpu_tensor = preprocess_image(
            self.image,
            device="cpu"
        )

        gpu_tensor = preprocess_image(
            self.image,
            device="cuda"
        )

        torch.testing.assert_close(
            cpu_tensor,
            gpu_tensor.cpu()
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)