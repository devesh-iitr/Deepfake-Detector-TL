# Image Preprocessing Module

## Overview

The image preprocessing module prepares photographs and
individual video frames for deep learning inference.

## Implementation

Source file: `src/image_processor.py`

The preprocessing pipeline performs the following operations:

1. Image loading and input validation.
2. BGR-to-RGB colour conversion.
3. Adaptive interpolation-based image resizing.
4. Pixel intensity scaling.
5. Channel-wise standardisation.
6. NumPy-to-PyTorch tensor conversion.
7. Batch dimension addition.
8. Automatic CPU or CUDA device selection.

## Current Configuration

| Parameter | Value |
|---|---|
| Input type | uint8 BGR image |
| Target resolution | 224 × 224 |
| Output format | NCHW |
| Output shape | (1, 3, 224, 224) |
| Output type | float32 |
| Downsampling | INTER_AREA |
| Upsampling | INTER_LINEAR |
| Device | CPU / CUDA |

The current preprocessing parameters are provisional and
will be aligned with the selected classification model.

## Usage

```python
from src.image_processor import process_file

tensor = process_file("samples/sample.jpg")

print(tensor.shape)
print(tensor.device)
```

## Testing

Run the automated test suite using:

```bash
python -m unittest discover -s tests -p "test_image_processor.py" -v
```

## Recorded Test Results

Date: 31 December 2026

| Metric | Result |
|---|---|
| Total tests | 19 |
| Passed | 19 |
| Failed | 0 |
| Skipped | 0 |
| Execution time | 1.664 seconds |

## Development Environment

- Python 3.12.10
- PyTorch 2.11.0+cu128
- NVIDIA GeForce RTX 3050 Laptop GPU
- Windows

## Current Limitations

- Direct square resizing can alter facial proportions.
- Face detection and cropping are yet to be integrated.
- Model-specific preprocessing remains to be finalised.
- Classification performance has not yet been evaluated.