import streamlit as st
import cv2
import numpy as np

# Load the image
img = cv2.imread(r"C:\\Users\\User\\OneDrive - MALLA REDDY GROUP OF INSTITUTIONS\\Desktop\\Savvii Malavath\\meee.jpg")

# Check if image loaded properly
if img is None:
    print("C:\\Users\\User\\OneDrive - MALLA REDDY GROUP OF INSTITUTIONS\\Desktop\\Savvii Malavath\\meee.jpg")
    exit()

cv2.imshow("Original Image", img)

# Convert to HSV (better for color filtering)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# ✅ RED color range — Note: red wraps around the hue range
lower_red1 = np.array([0, 120, 70])
upper_red1 = np.array([10, 255, 255])

lower_red2 = np.array([170, 120, 70])
upper_red2 = np.array([180, 255, 255])

# ✅ BLUE color range
lower_blue = np.array([100, 150, 0])
upper_blue = np.array([140, 255, 255])

# Create masks
mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask_red = cv2.bitwise_or(mask_red1, mask_red2)

mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

# Apply masks
result_red = cv2.bitwise_and(img, img, mask=mask_red)
result_blue = cv2.bitwise_and(img, img, mask=mask_blue)

# Show results
cv2.imshow("Red Masked Image", result_red)
cv2.imshow("Blue Masked Image", result_blue)

cv2.waitKey(0)
cv2.destroyAllWindows()
