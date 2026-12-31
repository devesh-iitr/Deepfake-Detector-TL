import cv2
import numpy as np
import torch

# Load image
image = cv2.imread("samples/sample.jpg")

if image is None:
    raise FileNotFoundError("Unable to load image")

# Convert BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Resize
image = cv2.resize(
    image,
    (224, 224),
    interpolation=cv2.INTER_AREA
)

# Normalisation
image = image.astype(np.float32) / 255.0

# Standardisation
mean = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

std = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

image = (image - mean) / std

print("\nNUMPY ARRAY")
print("Shape:", image.shape)
print("Data type:", image.dtype)

# Convert NumPy array to PyTorch tensor
tensor = torch.from_numpy(image)

print("\nPYTORCH TENSOR")
print("Shape:", tensor.shape)
print("Data type:", tensor.dtype)
print("Device:", tensor.device)

# Convert HWC to CHW
tensor = tensor.permute(2, 0, 1)

print("\nAFTER PERMUTATION")
print("Shape:", tensor.shape)

# Add batch dimension
tensor = tensor.unsqueeze(0)

print("\nAFTER ADDING BATCH")
print("Shape:", tensor.shape)

# Select computation device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Transfer tensor
tensor = tensor.to(device)

print("\nFINAL MODEL INPUT")
print("Shape:", tensor.shape)
print("Device:", tensor.device)
print("Data type:", tensor.dtype)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# Calculate tensor memory
memory = tensor.numel() * tensor.element_size()

print("Memory in bytes:", memory)
print("Memory in MB:", memory / 1000000)

# Verify centre pixel
print("\nCENTRE PIXEL")
print(tensor[0, :, 112, 112])

# Validate conversion
assert tensor.shape == (1, 3, 224, 224)
assert tensor.dtype == torch.float32
assert torch.isfinite(tensor).all().item()

print("\nAll validation checks passed.")