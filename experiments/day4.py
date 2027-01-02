"""Run with python -m experiments.day4 samples/sample.jpg"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch

from src.cnn_classifier import CNNClassifier, REVISION
from src.face_detector import FaceDetector
from src.image_processor import load_image
from src.video_processor import Frame, sample_video


def main():
    parser = argparse.ArgumentParser(description="Score face crops locally")
    parser.add_argument("path", type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--save", action="store_true", help="Write local JSON into samples/day4")
    args = parser.parse_args()
    frames = (sample_video(args.path, args.count) if args.video
              else [Frame(0, None, load_image(args.path))])
    detector = FaceDetector()
    classifier = None
    rows = []
    for frame in frames:
        faces = detector.detect(frame.bgr)
        row = dict(frame=frame.index, seconds=frame.seconds, faces=[])
        rows.append(row)
        print(f"Frame {frame.index}: {len(faces)} face(s)")
        for n, face in enumerate(faces, 1):
            if classifier is None:
                classifier = CNNClassifier("cpu" if args.cpu else None, args.offline)
                print("EfficientNet-B7 |", torch.__version__, "|", classifier.device)
            scores = classifier.predict(face.crop)
            row["faces"].append(dict(box=face.box, **asdict(scores)))
            print(f"  Face {n}: {scores.label} | Real {scores.real:.2%} | Fake {scores.fake:.2%}")
    if classifier is None:
        print("Inconclusive: no faces detected. Classifier was not run.")
    else:
        print("Per-face model scores only. No video verdict or proof of authenticity.")
    if args.save:
        folder = Path("samples/day4")
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / (args.path.name + ".json")
        dest.write_text(json.dumps(dict(revision=REVISION, frames=rows), indent=2), encoding="utf8")
        print("Saved", dest)


if __name__ == "__main__":
    main()
