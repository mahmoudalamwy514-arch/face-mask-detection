import numpy as np
import cv2
from tensorflow.keras.models import load_model

MODEL_PATH = "C:/Users/ELOott/Desktop/face-mask-detection/models/face_mask_detector.h5"
IMAGE_PATH = "C:/Users/ELOott/Desktop/face-mask-detection/test_images/test.jpg"

# تحميل النموذج
model = load_model(MODEL_PATH)
classes = ["Mask 😷", "No Mask ❌"]

# تحميل الصورة وتحويلها لـ RGB
img = cv2.imread(IMAGE_PATH)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (224,224))
img = img / 255.0
img = img.reshape(1,224,224,3)

# التنبؤ
prediction = model.predict(img)
result = classes[np.argmax(prediction)]
confidence = np.max(prediction) * 100

print("Prediction:", result)
print(f"Confidence: {confidence:.2f}%")
