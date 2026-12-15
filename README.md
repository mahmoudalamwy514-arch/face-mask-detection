# Face Mask Detection

A small computer vision project that classifies an image as **Mask** or **No Mask** with a CNN built using TensorFlow/Keras. I kept the training, single-image prediction, and Streamlit app in separate scripts.

![Application screenshot](Screenshot.png)

## What is included

- A CNN training script with image rescaling and training-only augmentation.
- A validation split and early stopping.
- A saved class-index mapping so prediction labels stay consistent with training.
- A script for testing one image.
- A Streamlit app for uploading an image.

## Tools

Python, TensorFlow/Keras, NumPy, OpenCV, Pillow, and Streamlit.

## Project structure

```text
face-mask-detection/
├── src/
│   ├── train.py
│   ├── predict.py
│   └── app.py
├── dataset/             # Add the image dataset locally
├── test_images/         # Add test.jpg for the prediction script
├── models/              # Generated model and class mapping
├── Screenshot.png
└── requirements.txt
```

## Setup

Python 3.10 is recommended.

```bash
git clone https://github.com/mahmoudalamwy514-arch/face-mask-detection.git
cd face-mask-detection
python -m venv .venv
```

Activate the environment and install the packages:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Dataset folders

Add your dataset under `dataset/` with one folder for each class:

```text
dataset/
├── with_mask/
└── without_mask/
```

The dataset is not included in this repository. Keep the same folder names when training and testing.

## Train the model

Run from the repository root:

```bash
python src/train.py
```

The script saves:

- `models/face_mask_detector.keras`
- `models/class_indices.json`

The validation images are rescaled but do not receive the random training augmentations.

## Predict one image

Place an image at `test_images/test.jpg`, then run:

```bash
python src/predict.py
```

## Open the Streamlit app

```bash
streamlit run src/app.py
```

Upload a JPG or PNG image in the browser.

## Limitations

This is an educational image-classification project. The confidence score is the model's output, not a guarantee of correctness. Performance depends on the dataset, image quality, class balance, and how representative the validation images are. It should not be used for safety-critical decisions.
