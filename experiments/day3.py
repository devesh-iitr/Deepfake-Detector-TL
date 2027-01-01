"""Run from the project root with python -m experiments.day3."""
import argparse
from pathlib import Path

import cv2

from src.face_detector import FaceDetector
from src.image_processor import load_image
from src.video_processor import Frame, sample_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--preview", action="store_true", help="Save annotated JPEGs in samples/day3")
    args = parser.parse_args()
    detector = FaceDetector()
    frames = (sample_video(args.path, args.count) if args.video
              else [Frame(0, None, load_image(args.path))])
    seen = hits = total = 0
    for frame in frames:
        seen += 1
        stamp = f" ~{frame.seconds:.3f}s" if frame.seconds is not None else ""
        print(f"Frame {frame.index}{stamp}")
        preview = frame.bgr.copy() if args.preview else None
        found = 0
        for box, tensor in detector.inputs(frame.bgr, "cpu" if args.cpu else None):
            found += 1
            print(" ", box, tuple(tensor.shape), tensor.device)
            if preview is not None:
                x, y, w, h = box
                cv2.rectangle(preview, (x, y), (x+w-1, y+h-1), (0, 220, 80), 2)
        if preview is not None:
            folder = Path("samples/day3")
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / f"{args.path.stem}_{frame.index:05}.jpg"
            if not cv2.imwrite(str(dest), preview):
                raise OSError(dest)
        if not found:
            print("  No face detected")
        hits += int(found > 0)
        total += found
    print(f"Frames with detections: {hits}/{seen}. Total face boxes: {total}.")


if __name__ == "__main__":
    main()
