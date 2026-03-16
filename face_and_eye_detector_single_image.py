import cv2 as cv
import os

# Load cascades
face_cascade = cv.CascadeClassifier("haarcascades/haarcascade_frontalface_default.xml")
eye_cascade = cv.CascadeClassifier("haarcascades/haarcascade_eye.xml")

# Supported image extensions
SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp", ".avif")

image_path = "images/test6"  # without extension

# Find image with any supported extension
img = None
for ext in SUPPORTED_EXT:
    if os.path.exists(image_path + ext):
        img = cv.imread(image_path + ext)
        break

if img is None:
    raise ValueError("No supported image format found.")

gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(gray, 1.3, 5)

for (x, y, w, h) in faces:
    cv.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

    roi_gray = gray[y:y+h, x:x+w]
    roi_color = img[y:y+h, x:x+w]

    eyes = eye_cascade.detectMultiScale(roi_gray)
    for (ex, ey, ew, eh) in eyes:
        cv.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

cv.imshow("Image", img)
cv.waitKey(0)
cv.destroyAllWindows()
