import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "face_mask_detector.keras"
CLASS_MAP_PATH = PROJECT_ROOT / "models" / "class_indices.json"

st.set_page_config(page_title="Face Mask Detection", page_icon="😷")
st.title("Face Mask Detection")
st.write("Upload an image to classify it using the trained image model.")

@st.cache_resource
def load_detector():
    if not MODEL_PATH.is_file() or not CLASS_MAP_PATH.is_file():
        raise FileNotFoundError(
            "Model files are missing. Run python src/train.py after adding the dataset."
        )
    model = load_model(MODEL_PATH)
    with CLASS_MAP_PATH.open(encoding="utf-8") as file:
        class_indices = json.load(file)
    return model, {index: label for label, index in class_indices.items()}

try:
    model, index_to_label = load_detector()
except (OSError, ValueError, json.JSONDecodeError) as error:
    st.error(str(error))
    st.stop()

friendly_names = {"with_mask": "Mask", "without_mask": "No Mask"}
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        image_array = np.asarray(image.resize((224, 224)), dtype="float32") / 255.0
        image_array = np.expand_dims(image_array, axis=0)
        probabilities = model.predict(image_array, verbose=0)[0]

        predicted_index = int(np.argmax(probabilities))
        label = index_to_label[predicted_index]
        prediction = friendly_names.get(label, label.replace("_", " ").title())
        confidence = float(probabilities[predicted_index])

        st.success(f"Prediction: {prediction}")
        st.metric("Model confidence", f"{confidence * 100:.2f}%")
        st.caption(
            "Confidence is the model's output score, not a guarantee that the prediction is correct."
        )
    except (OSError, ValueError) as error:
        st.error(f"Could not process this image: {error}")
