"""Day 4. EfficientNet-B7 face scores using a pinned PyTorch 2.11 export."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import cv2
import torch
import torch.nn.functional as F

from .image_processor import validate_image

REVISION = "4acc494f37eb63d7457166eff2acb45c5b04b9a6"
FILENAME = "model-torch2.11.pt2"
URL = ("https://huggingface.co/tomas-gajarsky/facetorch-deepfake-efficientnet-b7/"
       f"resolve/{REVISION}/{FILENAME}")
SHA256 = "97b49a70174c0d4f72d9d510d817bdc49a907af9af0242a6a1ba934a7cc9e4b7"
CACHE = Path.home() / ".cache" / "deepfake-tl" / REVISION / FILENAME


def verify(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Model checksum mismatch. Remove {path} and retry.")


def weights(offline=False):
    if CACHE.is_file():
        verify(CACHE)
        return CACHE
    if offline:
        raise FileNotFoundError("Run once without --offline to cache the checkpoint.")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading EfficientNet-B7 to the user cache...", flush=True)
    with tempfile.TemporaryDirectory(dir=CACHE.parent) as folder:
        temp = Path(folder) / FILENAME
        with urlopen(URL, timeout=120) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        verify(temp)
        os.replace(temp, CACHE)
    return CACHE


def prepare_face(bgr):
    """Convert an unprocessed Day 3 BGR crop to a 380px RGB batch."""
    validate_image(bgr)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
    x = F.interpolate(x, size=(380, 380), mode="bilinear",
                      align_corners=False, antialias=True)
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous()


@dataclass(frozen=True)
class Scores:
    real: float
    fake: float
    label: str


def interpret(logit):
    if logit.shape != (1, 1) or not torch.isfinite(logit).all().item():
        raise ValueError("Expected one finite logit per face")
    fake = torch.sigmoid(logit.double()).item()
    # Provisional abstention band, to be evaluated on held-out data.
    label = "Fake" if fake >= 0.70 else "Real" if fake <= 0.30 else "Inconclusive"
    return Scores(1 - fake, fake, label)


class CNNClassifier:
    def __init__(self, device=None, offline=False):
        if torch.__version__.split(".")[:2] != ["2", "11"]:
            raise RuntimeError("This export requires PyTorch 2.11.x. Check your Day 1 environment.")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        path = weights(offline)
        # The exported graph already has inference behaviour baked in.
        self.model = torch.export.load(path).module().to(self.device)

    @torch.inference_mode()
    def predict(self, bgr):
        return interpret(self.model(prepare_face(bgr).to(self.device)))
