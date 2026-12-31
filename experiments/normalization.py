import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
image = cv2.imread("samples/sample.jpg")

if image is None:
    raise FileNotFoundError("Unable to load image")

# Convert BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Resize image
image = cv2.resize(
    image,
    (224, 224),
    interpolation=cv2.INTER_AREA
)

# Normalisation
normalized = image.astype(np.float32) / 255.0

# Reference statistics
mean = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

std = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

# Standardisation
standardized = (normalized - mean) / std

# Original image statistics
print("\nORIGINAL IMAGE")
print("Data type:", image.dtype)
print("Minimum:", image.min())
print("Maximum:", image.max())
print("Memory:", image.nbytes)

# Normalised image statistics
print("\nNORMALIZED IMAGE")
print("Data type:", normalized.dtype)
print("Minimum:", normalized.min())
print("Maximum:", normalized.max())
print("Memory:", normalized.nbytes)

# Standardised image statistics
print("\nSTANDARDIZED IMAGE")
print("Data type:", standardized.dtype)
print("Minimum:", standardized.min())
print("Maximum:", standardized.max())
print("Memory:", standardized.nbytes)

# Compare centre pixel
print("\nCENTRE PIXEL COMPARISON")
print("Original:", image[112, 112])
print("Normalized:", normalized[112, 112])
print("Standardized:", standardized[112, 112])

# Plot intensity distributions
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.hist(image.ravel(), bins=50, color="blue")
plt.title("Original")

plt.subplot(1, 3, 2)
plt.hist(normalized.ravel(), bins=50, color="green")
plt.title("Normalized")

plt.subplot(1, 3, 3)
plt.hist(standardized.ravel(), bins=50, color="orange")
plt.title("Standardized")

plt.tight_layout()
plt.show()