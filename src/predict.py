import json
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "face_mask_detector.keras"
CLASS_MAP_PATH = PROJECT_ROOT / "models" / "class_indices.json"
IMAGE_PATH = PROJECT_ROOT / "test_images" / "test.jpg"

for required_path in (MODEL_PATH, CLASS_MAP_PATH, IMAGE_PATH):
    if not required_path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {required_path}. "
            "Train the model and add test_images/test.jpg before prediction."
        )

model = load_model(MODEL_PATH)
with CLASS_MAP_PATH.open(encoding="utf-8") as file:
    class_indices = json.load(file)

index_to_label = {index: label for label, index in class_indices.items()}
friendly_names = {"with_mask": "Mask", "without_mask": "No Mask"}

image = cv2.imread(str(IMAGE_PATH))
if image is None:
    raise ValueError(f"Could not read image: {IMAGE_PATH}")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (224, 224)).astype("float32") / 255.0
image = np.expand_dims(image, axis=0)

probabilities = model.predict(image, verbose=0)[0]
predicted_index = int(np.argmax(probabilities))
label = index_to_label[predicted_index]
prediction = friendly_names.get(label, label.replace("_", " ").title())

print(f"Prediction: {prediction}")
print(f"Confidence: {probabilities[predicted_index] * 100:.2f}%")
