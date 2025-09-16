import cv2
import numpy as np
import matplotlib.pyplot as plt
import urllib.request

# Download a sample image (dog image from OpenCV GitHub)
url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg"
resp = urllib.request.urlopen(url)
image_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
img = cv2.imdecode(image_array, cv2.IMREAD_GRAYSCALE)  # load as grayscale

# Define kernels
blur_kernel = np.ones((5,5), np.float32)/25
edge_kernel = np.array([[-1,-1,-1], [-1,8,-1], [-1,-1,-1]])

# Apply filters
blurred = cv2.filter2D(img, -1, blur_kernel)
edges = cv2.filter2D(img, -1, edge_kernel)

# Show results
plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.imshow(img, cmap='gray'); plt.title("Original")
plt.subplot(1,3,2); plt.imshow(blurred, cmap='gray'); plt.title("Blurred")
plt.subplot(1,3,3); plt.imshow(edges, cmap='gray'); plt.title("Edges")
plt.show()
