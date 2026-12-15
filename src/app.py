from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "face_mask_detector.keras"

st.set_page_config(page_title="Face Mask Detection", page_icon="😷")
st.title("Face Mask Detection")
st.write("Upload an image to classify it as Mask or No Mask.")

@st.cache_resource
def get_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train it first using python src/train.py."
        )
    return load_model(MODEL_PATH)

try:
    model = get_model()
except (OSError, ValueError) as error:
    st.error(str(error))
    st.stop()

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        image_array = np.asarray(image)
        image_array = cv2.resize(image_array, (224, 224))
        image_array = image_array.astype("float32") / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        probabilities = model.predict(image_array, verbose=0)[0]
        class_names = ["Mask", "No Mask"]
        predicted_index = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_index])

        st.success(f"Prediction: {class_names[predicted_index]}")
        st.metric("Confidence", f"{confidence * 100:.2f}%")
    except (OSError, ValueError) as error:
        st.error(f"Could not process this image: {error}")
