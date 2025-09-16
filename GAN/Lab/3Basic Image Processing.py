import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load grayscale image
img = cv2.imread('sample.jpg', 0)

# Simple kernels
blur_kernel = np.ones((5,5), np.float32)/25
edge_kernel = np.array([[-1,-1,-1], [-1,8,-1], [-1,-1,-1]])

# Apply filtering
blurred = cv2.filter2D(img, -1, blur_kernel)
edges = cv2.filter2D(img, -1, edge_kernel)

# Show results
plt.subplot(1,3,1); plt.imshow(img, cmap='gray'); plt.title("Original")
plt.subplot(1,3,2); plt.imshow(blurred, cmap='gray'); plt.title("Blurred")
plt.subplot(1,3,3); plt.imshow(edges, cmap='gray'); plt.title("Edges")
plt.show()
