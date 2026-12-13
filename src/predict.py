"""[Person B] Trained model load kora + ekta chhobir prediction (app eta use kore)."""
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras

from .config import EFFNET_MODEL_FILE, IMG_SIZE, MODELS_DIR
from .data import load_class_names


def load_model_and_classes(model_file=EFFNET_MODEL_FILE, models_dir=MODELS_DIR):
    model = keras.models.load_model(models_dir / model_file, compile=False)
    class_names = load_class_names(models_dir)
    return model, class_names


def preprocess(pil_img):
    """PIL image -> (224, 224, 3) float32 array (0-255), training pipeline er moto-i resize.
    Phone er photo te EXIF rotation thake, tai exif_transpose lage."""
    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    arr = tf.convert_to_tensor(np.array(img))
    arr = tf.image.resize(arr, (IMG_SIZE, IMG_SIZE))
    arr = tf.cast(tf.cast(arr, tf.uint8), tf.float32)
    return arr.numpy()


def predict_top_k(model, class_names, img_arr, k=3):
    """[(class_name, probability), ...] sorted, shobcheye confident prothome."""
    probs = model.predict(img_arr[None], verbose=0)[0]
    order = np.argsort(probs)[::-1][:k]
    return [(class_names[i], float(probs[i])) for i in order]
