import cv2
import matplotlib.pyplot as plt

# Load image
image = cv2.imread("samples/sample.jpg")

if image is None:
    raise FileNotFoundError("Unable to load image")

# Convert BGR to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Extract dimensions
height, width, channels = image.shape

# Compare pixel values
print("Original BGR pixel:", image[0, 0])
print("Converted RGB pixel:", rgb_image[0, 0])

print("Centre BGR pixel:", image[height // 2, width // 2])
print("Centre RGB pixel:", rgb_image[height // 2, width // 2])

# Create comparison window
plt.figure(figsize=(12, 5))

# Incorrect colour interpretation
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("BGR interpreted as RGB")
plt.axis("off")

# Correct colour interpretation
plt.subplot(1, 2, 2)
plt.imshow(rgb_image)
plt.title("Correct RGB Image")
plt.axis("off")

plt.tight_layout()
plt.show()