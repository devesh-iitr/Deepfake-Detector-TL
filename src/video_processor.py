"""Uniform sampling for short, local video files."""
from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np


@dataclass
class Frame:
    index: int
    seconds: float | None
    bgr: np.ndarray


def sample_indices(total, count):
    """Include both endpoints, or the middle frame for one sample."""
    if type(count) is not int or count < 1 or total < 1:
        raise ValueError("Expected positive frame and sample counts")
    if count == 1:
        return [total // 2]
    return np.linspace(0, total - 1, min(total, count)).round().astype(int).tolist()


def sample_video(path, count=16, max_frames=3600):
    """Yield one frame at a time. Times are estimates from nominal FPS."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        # Count readable frames instead of trusting possibly inaccurate metadata.
        total = 0
        while cap.grab():
            total += 1
            if total > max_frames:
                raise ValueError(f"Clip exceeds {max_frames} frames")
        if not total:
            raise ValueError("Video contains no readable frames")
        targets = set(sample_indices(total, count))
        cap.release()
        if not cap.open(str(path)):
            raise ValueError("Could not reopen video")
        for i in range(total):
            if not cap.grab():
                raise ValueError(f"Video stopped at frame {i}")
            if i in targets:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    raise ValueError(f"Cannot decode frame {i}")
                seconds = i / fps if math.isfinite(fps) and fps > 0 else None
                yield Frame(i, seconds, frame)
    finally:
        cap.release()
