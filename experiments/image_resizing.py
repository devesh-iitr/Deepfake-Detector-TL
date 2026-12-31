import cv2
import matplotlib.pyplot as plt

# Load image
image = cv2.imread("samples/sample.jpg")

if image is None:
    raise FileNotFoundError("Unable to load image")

# Convert to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Target resolution
target_size = (224, 224)

# Different interpolation methods
nearest = cv2.resize(
    image, target_size,
    interpolation=cv2.INTER_NEAREST
)

linear = cv2.resize(
    image, target_size,
    interpolation=cv2.INTER_LINEAR
)

cubic = cv2.resize(
    image, target_size,
    interpolation=cv2.INTER_CUBIC
)

area = cv2.resize(
    image, target_size,
    interpolation=cv2.INTER_AREA
)

# Display numerical information
print("Original shape:", image.shape)
print("Resized shape:", area.shape)

print("Original memory:", image.nbytes)
print("Resized memory:", area.nbytes)

reduction = (1 - area.nbytes / image.nbytes) * 100

print("Memory reduction:", round(reduction, 2), "%")

# Visual comparison
images = [nearest, linear, cubic, area]

titles = [
    "Nearest Neighbour",
    "Bilinear",
    "Bicubic",
    "Area"
]

plt.figure(figsize=(9, 9))

for i in range(4):
    plt.subplot(2, 2, i + 1)
    plt.imshow(images[i])
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()