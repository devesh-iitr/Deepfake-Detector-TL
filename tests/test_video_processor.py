import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.video_processor import sample_indices, sample_video


class VideoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "clip.avi"

    def test_endpoints(self):
        self.assertEqual(sample_indices(13, 4), [0, 4, 8, 12])

    def test_middle(self):
        self.assertEqual(sample_indices(9, 1), [4])

    def test_short(self):
        self.assertEqual(sample_indices(3, 16), [0, 1, 2])

    def test_invalid_count(self):
        for value in (0, -2, 1.5):
            with self.assertRaises(ValueError):
                sample_indices(3, value)

    def test_missing(self):
        with self.assertRaises(FileNotFoundError):
            list(sample_video(self.path))

    def test_corrupt(self):
        self.path.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            list(sample_video(self.path))

    def make_clip(self):
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
        try:
            self.assertTrue(writer.isOpened(), "MJPG writer unavailable")
            for i in range(11):
                writer.write(np.full((64, 96, 3), i * 20, np.uint8))
        finally:
            writer.release()

    def test_decode_and_timing(self):
        self.make_clip()
        frames = list(sample_video(self.path, 3))
        self.assertEqual([f.index for f in frames], [0, 5, 10])
        for f in frames:
            self.assertAlmostEqual(f.seconds, f.index / 10)
            self.assertAlmostEqual(f.bgr.mean(), 20 * f.index, delta=4)

    def test_limit(self):
        self.make_clip()
        with self.assertRaisesRegex(ValueError, "exceeds"):
            list(sample_video(self.path, max_frames=5))
