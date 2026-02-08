import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

MODEL_PATH = "C:/Users/ELOott/Desktop/face-mask-detection/models/face_mask_detector.h5"

st.set_page_config(page_title="Face Mask Detection", page_icon="😷")
st.title("🟢 Face Mask Detection App")
st.write("Upload an image and the model will predict if the person is wearing a mask or not.")

# تحميل النموذج
model = load_model(MODEL_PATH)
classes = ["Mask 😷", "No Mask ❌"]

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded Image', use_column_width=True)

    img_array = np.array(image)
    img_array = cv2.resize(img_array, (224,224)) / 255.0
    img_array = img_array.reshape(1,224,224,3)

    prediction = model.predict(img_array)
    result = classes[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    st.success(f"Prediction: {result}")
    st.info(f"Confidence: {confidence:.2f}%")
