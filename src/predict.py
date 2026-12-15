from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "face_mask_detector.keras"
IMAGE_PATH = PROJECT_ROOT / "test_images" / "test.jpg"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}. Train it first with: python src/train.py"
    )

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(f"Test image not found: {IMAGE_PATH}")

model = load_model(MODEL_PATH)
class_names = ["Mask", "No Mask"]

image = cv2.imread(str(IMAGE_PATH))
if image is None:
    raise ValueError(f"Could not read image: {IMAGE_PATH}")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (224, 224)).astype("float32") / 255.0
image = np.expand_dims(image, axis=0)

probabilities = model.predict(image, verbose=0)[0]
predicted_index = int(np.argmax(probabilities))

print(f"Prediction: {class_names[predicted_index]}")
print(f"Confidence: {probabilities[predicted_index] * 100:.2f}%")
