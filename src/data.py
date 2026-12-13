"""Data loading, stratified split, tf.data pipeline. (Shared: duijon-i use kore)

Dujon-i same SEED diye same split pay, tai CNN vs EfficientNet er test set ek-i thake.
"""
import glob
import json
import os

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from .config import BATCH_SIZE, CLASS_NAMES_FILE, IMG_SIZE, MODELS_DIR, SEED

IMG_EXTS = ("jpg", "jpeg", "png", "bmp")


def find_images(data_dir):
    """Folder er bhitor sob image khuje ber kore. Folder er naam = class.
    Path e 'augment' thakle skip kore (data leakage er karone)."""
    found = []
    for ext in IMG_EXTS:
        found += glob.glob(os.path.join(data_dir, "**", f"*.{ext}"), recursive=True)
        found += glob.glob(os.path.join(data_dir, "**", f"*.{ext.upper()}"), recursive=True)
    paths = []
    for p in sorted(set(found)):
        if "augment" in os.path.relpath(p, data_dir).lower():
            continue
        paths.append(p)
    labels_str = [os.path.basename(os.path.dirname(p)) for p in paths]
    return paths, labels_str


def get_splits(data_dir, seed=SEED):
    """70/15/15 stratified split. Returns dict with class_names and (paths, labels) per split."""
    paths, labels_str = find_images(data_dir)
    if not paths:
        raise FileNotFoundError(f"'{data_dir}' er bhitor kono image paoa jayni.")
    class_names = sorted(set(labels_str))
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    labels = np.array([class_to_idx[l] for l in labels_str])

    p_train, p_tmp, y_train, y_tmp = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=seed)
    p_val, p_test, y_val, y_test = train_test_split(
        p_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    return {
        "class_names": class_names,
        "train": (p_train, y_train),
        "val": (p_val, y_val),
        "test": (p_test, y_test),
    }


def load_img(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return tf.cast(img, tf.uint8), label


def make_ds(paths, labels, training, batch_size=BATCH_SIZE):
    """Image path -> read -> resize -> cache -> batch. Output image: float32, range 0-255."""
    ds = tf.data.Dataset.from_tensor_slices((list(paths), np.asarray(labels)))
    ds = ds.map(load_img, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(1000, seed=SEED)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def get_class_weights(y_train, num_classes):
    """Imbalanced class er jonno: chhoto class er bhul e beshi 'shasti'."""
    w = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
    return dict(enumerate(w))


def get_augmentation():
    """Shudhu training e active thake (flip/rotate/zoom)."""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.1),
    ], name="augmentation")


def save_class_names(class_names, models_dir=MODELS_DIR):
    """App ke jante hobe prediction er number kon class. Order bhul hole vul rog dekhabe!"""
    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / CLASS_NAMES_FILE, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)


def load_class_names(models_dir=MODELS_DIR):
    with open(models_dir / CLASS_NAMES_FILE, encoding="utf-8") as f:
        return json.load(f)
