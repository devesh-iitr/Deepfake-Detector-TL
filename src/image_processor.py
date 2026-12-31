"""
Image preprocessing module for the Deepfake Detection project.

Supports image loading, validation, colour conversion,
resizing, normalisation and PyTorch tensor conversion.
"""

from pathlib import Path

import cv2
import numpy as np
import torch


# Default preprocessing configuration
IMAGE_SIZE = 224

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


def load_image(image_path):
    """Load a colour image from disk."""

    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Image file does not exist: {path}"
        )

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(
            f"Unable to decode image: {path}"
        )

    return image


def validate_image(image):
    """Validate an input BGR image."""

    if not isinstance(image, np.ndarray):
        raise TypeError("Input must be a NumPy array")

    if image.size == 0:
        raise ValueError("Image is empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel image")

    if image.dtype != np.uint8:
        raise TypeError("Expected uint8 image data")


def preprocess_image(image, device=None):
    """Convert a BGR image into a batched RGB tensor."""

    validate_image(image)

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Select interpolation method
    height, width = image.shape[:2]

    interpolation = (
        cv2.INTER_AREA
        if height >= IMAGE_SIZE and width >= IMAGE_SIZE
        else cv2.INTER_LINEAR
    )

    # Resize image
    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=interpolation
    )

    # Normalise pixel values
    image = image.astype(np.float32) / 255.0

    # Standardise colour channels
    image = (image - MEAN) / STD

    # Convert NumPy array to PyTorch tensor
    tensor = torch.from_numpy(image)

    # Convert HWC to CHW
    tensor = tensor.permute(2, 0, 1).contiguous()

    # Add batch dimension
    tensor = tensor.unsqueeze(0)

    # Automatically select CPU or GPU
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Transfer tensor to selected device
    tensor = tensor.to(device)

    return tensor


def process_file(image_path, device=None):
    """Execute the complete image preprocessing pipeline."""

    image = load_image(image_path)

    return preprocess_image(image, device)