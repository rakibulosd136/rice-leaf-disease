"""[Person A] ANN baseline + Custom CNN."""
from tensorflow import keras
from tensorflow.keras import layers

from .config import IMG_SIZE
from .data import get_augmentation


def build_ann(num_classes, img_size=IMG_SIZE):
    """ANN baseline (lab er moto Dense layer). Chhobi 64x64 e chhoto kore Flatten kora hoy,
    tai pixel er position er tothyo harie jay -> accuracy kom hobe."""
    model = keras.Sequential([
        layers.Input((img_size, img_size, 3)),
        layers.Resizing(64, 64),
        layers.Rescaling(1. / 255),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ], name="ann_baseline")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_cnn(num_classes, img_size=IMG_SIZE):
    """Custom CNN: 4 x (Conv2D + MaxPool), tarpor Flatten -> Dense head (ANN er moto)."""
    model = keras.Sequential([
        layers.Input((img_size, img_size, 3)),
        get_augmentation(),
        layers.Rescaling(1. / 255),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ], name="custom_cnn")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
