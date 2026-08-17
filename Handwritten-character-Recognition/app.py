import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# -----------------------------
# Load the trained model
# -----------------------------
MODEL_PATH = "model/digit_cnn.keras"

if not os.path.exists(MODEL_PATH):
    print(" Model not found!")
    print(f"Expected at: {MODEL_PATH}")
    exit()

model = load_model(MODEL_PATH)

IMAGE_PATH = "digit.png"

if not os.path.exists(IMAGE_PATH):
    print(" digit.png not found!")
    print(f"Current Folder: {os.getcwd()}")
    print("\nFiles in current folder:")
    for file in os.listdir():
        print(" -", file)
    exit()

image = cv2.imread(IMAGE_PATH)

if image is None:
    print(" Unable to read the image.")
    exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

gray = cv2.resize(gray, (28, 28))

#gray = cv2.bitwise_not(gray)

gray = gray.astype("float32") / 255.0

gray = gray.reshape(1, 28, 28, 1)


prediction = model.predict(gray, verbose=0)

digit = np.argmax(prediction)

confidence = np.max(prediction) * 100

print(f"\n Predicted Digit : {digit}")
print(f" Confidence      : {confidence:.2f}%")

cv2.putText(
    image,
    f"Digit: {digit}",
    (10, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2,
)
cv2.imshow("Handwritten Digit Recognition", image)
cv2.waitKey(0)
cv2.destroyAllWindows()