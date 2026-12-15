# Face Mask Detection

A computer vision project that classifies an input image as **Mask** or **No Mask** using a convolutional neural network built with TensorFlow/Keras.

## Features

- Train a CNN using images organized by class folders.
- Apply image rescaling and data augmentation.
- Predict the class and confidence for a test image.
- Run an interactive Streamlit interface to upload an image.

## Tech Stack

- Python
- TensorFlow / Keras
- OpenCV
- Streamlit
- NumPy
- Pillow

## Repository Structure

```text
face-mask-detection/
├── src/
│   ├── train.py
│   ├── predict.py
│   └── app.py
├── dataset/          # Not included; provide your own data
├── test_images/      # Optional local test images
├── models/           # Generated model files (not committed)
├── Screenshot.png
└── requirements.txt
```

## Setup

Use Python 3.10 in a virtual environment:

```bash
git clone https://github.com/mahmoudalamwy514-arch/face-mask-detection.git
cd face-mask-detection
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Dataset Layout

Place the dataset in `dataset/`, with one subfolder per class. For example:

```text
dataset/
├── with_mask/
└── without_mask/
```

The folder names are used by Keras as class labels. The dataset is not included in this repository.

## Train

```bash
python src/train.py
```

The trained model is saved to `models/face_mask_detector.h5`.

## Predict

Place an image at `test_images/test.jpg`, then run:

```bash
python src/predict.py
```

## Run the Web App

```bash
streamlit run src/app.py
```

Upload a JPG or PNG image through the application.

## Notes

- Training and inference require a local dataset and a trained model; these files are intentionally excluded from Git.
- Model quality depends on dataset size, class balance, image quality, and the train/validation split.
- This is an educational computer vision project, not a safety-critical detection system.
