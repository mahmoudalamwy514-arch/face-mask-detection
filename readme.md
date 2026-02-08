 Face Mask Detection

![Face Mask Detection](screenshot.png)  <!-- Optional: ضع صورة أو screenshot هنا -->

## Description
This project is a **Face Mask Detection** system using **Deep Learning (Convolutional Neural Networks)**.  
It can detect whether a person is wearing a mask or not in real-time images.

The goal of this project is to demonstrate my skills in **Computer Vision**, **Deep Learning**, and **AI project deployment**.

---

## Features
- Detects **mask** vs **no mask** in images.
- Provides **accuracy and loss metrics** during training.
- Can be extended to **real-time webcam detection**.
- Clean and organized project structure for portfolio showcase.

---

## Tech Stack
- **Python 3.10**
- **TensorFlow / Keras** (Deep Learning)
- **OpenCV** (Image processing)
- **Streamlit** (Web deployment)
- **NumPy / Pandas** (Data manipulation)
- **Matplotlib** (Visualization)

---

## Project Structure
face-mask-detection/
│
├── src/
│ ├── train.py # Train the model
│ ├── predict.py # Predict mask/no mask on images
│ └── app.py # Streamlit app
│
├── models/ # Saved models (not included in repo)
│ └── face_mask_detector.h5
│
├── dataset/ # Training images (not included)
├── test_images/ # Test images
├── requirements.txt
├── .gitignore
└── README.md

# Clone the repo
git clone https://github.com/mahmoudalamwy514-arch/face-mask-detection.git
cd face-mask-detection

# Create a virtual environment (recommended)
python -m venv venv
# Windows
.\venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# 1. Train the model
python src/train.py

# 2. Predict on an image
python src/predict.py

# 3. Run the Streamlit app
python -m streamlit run src/app.py

> **Note:** The dataset and trained model are **not included**.  
> You can train your own model using `train.py`.
