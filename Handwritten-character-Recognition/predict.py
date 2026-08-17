import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("model/digit_cnn.keras")

# Load image
image = cv2.imread("digit.png", cv2.IMREAD_GRAYSCALE)

if image is None:
    print("digit.png not found!")
    exit()

# Resize
image = cv2.resize(image, (28, 28))

# Invert colors
image = cv2.bitwise_not(image)

# Normalize
image = image.astype("float32") / 255.0

# Reshape
image = image.reshape(1, 28, 28, 1)

# Predict
prediction = model.predict(image)

digit = np.argmax(prediction)

confidence = np.max(prediction) * 100

print("Predicted Digit:", digit)
print(f"Confidence: {confidence:.2f}%")