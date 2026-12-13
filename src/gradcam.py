"""[Person B] Grad-CAM: model chhobir kon jayga dekhe decision nilo."""
import matplotlib
import numpy as np
import tensorflow as tf

from .config import IMG_SIZE
from .effnet_model import get_backbone


def gradcam_heatmap(model, img, class_index=None):
    """img: (H, W, 3) array, value 0-255. Returns (heatmap 0-1 shape (IMG_SIZE, IMG_SIZE), class_index)."""
    idx, backbone = get_backbone(model)
    head_layers = model.layers[idx + 1:]  # GAP -> Dropout -> Dense

    x = tf.convert_to_tensor(np.asarray(img)[None], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv = backbone(x, training=False)
        tape.watch(conv)
        y = conv
        for layer in head_layers:
            y = layer(y)
        if class_index is None:
            class_index = int(tf.argmax(y[0]))
        score = y[:, class_index]

    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv[0] * weights, axis=-1)
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., tf.newaxis], (IMG_SIZE, IMG_SIZE))[..., 0].numpy()
    return cam, class_index


def overlay_heatmap(img, cam, alpha=0.4):
    """Chhobir upor heatmap boshiye uint8 image dey."""
    img = np.asarray(img, dtype=np.float32)
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255.0
    blended = (1 - alpha) * img + alpha * heat
    return np.clip(blended, 0, 255).astype(np.uint8)
