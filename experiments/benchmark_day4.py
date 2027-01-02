"""Measure a labelled single-face image set. No downloads until inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter


def labelled_files(root):
    seen = set()
    for label in ("real", "fake"):
        paths = sorted(p for p in (root / label).rglob("*")
                       if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        if not paths:
            raise ValueError(f"Add labelled images to {root / label}")
        for path in paths:
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate image bytes at {path}")
            seen.add(digest)
            yield label, path, digest


def ratio(a, b):
    return a / b if b else None


def summary(rows):
    counts = Counter((r["truth"], r["decision"]) for r in rows)
    tp, fn = counts["fake", "fake"], counts["fake", "real"]
    tn, fp = counts["real", "real"], counts["real", "fake"]
    decided = tp + tn + fp + fn
    times = sorted(r["ms"] for r in rows if "ms" in r)
    return {
        "images": len(rows), "decided": decided, "coverage": ratio(decided, len(rows)),
        "outcomes_by_truth": {label: dict(Counter(r["decision"] for r in rows if r["truth"] == label))
                              for label in ("real", "fake")},
        "decided_only": {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": ratio(tp + tn, decided), "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "f1": ratio(2*tp, 2*tp + fp + fn),
            "false_positive_rate": ratio(fp, fp + tn)
        },
        "fake_detection_rate_all_fake_inputs": ratio(tp, sum(r["truth"] == "fake" for r in rows)),
        "median_warm_face_ms": median(times) if times else None
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    files = list(labelled_files(args.root))
    import torch
    from src.cnn_classifier import CNNClassifier, REVISION
    from src.face_detector import FaceDetector
    from src.image_processor import load_image
    detector = FaceDetector()
    model = CNNClassifier("cpu" if args.cpu else None)
    rows = []
    warm = False
    for truth, path, digest in files:
        row = dict(truth=truth, sha256=digest)
        rows.append(row)
        try:
            image = load_image(path)
        except (ValueError, OSError):
            row["decision"] = "unreadable"
            continue
        faces = detector.detect(image)
        if len(faces) != 1:
            row["decision"] = "no_face" if not faces else "multiple_faces"
            continue
        crop = faces[0].crop
        if not warm:
            model.predict(crop)
            warm = True
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        score = model.predict(crop)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        row.update(ms=(perf_counter()-start)*1000, decision=score.label.lower(), fake=score.fake)
    result = summary(rows)
    report = dict(revision=REVISION, torch=torch.__version__, device=str(model.device),
                  hardware=torch.cuda.get_device_name() if model.device.type == "cuda" else "CPU",
                  thresholds=[0.30, 0.70], summary=result, rows=rows)
    dest = Path("samples/day4/benchmark.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))
    print("Saved", dest)


if __name__ == "__main__":
    main()
