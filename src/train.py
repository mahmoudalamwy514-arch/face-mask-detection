import json
from pathlib import Path

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "dataset"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "face_mask_detector.keras"
CLASS_MAP_PATH = MODEL_DIR / "class_indices.json"

if not DATASET_PATH.is_dir():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}. "
        "Add two class folders, for example with_mask/ and without_mask/."
    )

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,
    rotation_range=15,
    zoom_range=0.15,
    horizontal_flip=True,
)
validation_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,
)

common_args = {
    "directory": str(DATASET_PATH),
    "target_size": (224, 224),
    "batch_size": 32,
    "class_mode": "categorical",
    "seed": 42,
}

train_data = train_datagen.flow_from_directory(
    **common_args, subset="training", shuffle=True
)
val_data = validation_datagen.flow_from_directory(
    **common_args, subset="validation", shuffle=False
)

if train_data.num_classes != 2:
    raise ValueError(
        f"Expected exactly 2 class folders, found {train_data.num_classes}."
    )
if train_data.class_indices != val_data.class_indices:
    raise ValueError("Training and validation class mappings do not match.")

model = Sequential(
    [
        Input(shape=(224, 224, 3)),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(train_data.num_classes, activation="softmax"),
    ]
)

model.compile(
    optimizer=Adam(),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
)
model.fit(
    train_data,
    epochs=15,
    validation_data=val_data,
    callbacks=[early_stopping],
)

model.save(MODEL_PATH)
with CLASS_MAP_PATH.open("w", encoding="utf-8") as file:
    json.dump(train_data.class_indices, file, indent=2)

print(f"Model saved to: {MODEL_PATH}")
print(f"Class mapping saved to: {CLASS_MAP_PATH}")
