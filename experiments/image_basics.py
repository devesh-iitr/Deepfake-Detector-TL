import cv2
import numpy as np

# Read the image
image = cv2.imread("samples/sample.jpg")

# Check whether loading succeeded
if image is None:
    raise FileNotFoundError("Unable to load image")

# Display basic information
print("Image type:", type(image))
print("Image shape:", image.shape)
print("Data type:", image.dtype)
print("Dimensions:", image.ndim)
print("Total elements:", image.size)

# Extract dimensions
height, width, channels = image.shape

print("Height:", height)
print("Width:", width)
print("Channels:", channels)

# Examine individual pixels
print("First pixel:", image[0, 0])
print("Centre pixel:", image[height // 2, width // 2])

# Examine pixel intensity range
print("Minimum intensity:", np.min(image))
print("Maximum intensity:", np.max(image))

# Calculate memory consumption
print("Memory in bytes:", image.nbytes)
print("Memory in MB:", image.nbytes / 1000000)

# Display image
cv2.imshow("Original Image", image)

cv2.waitKey(0)
cv2.destroyAllWindows()