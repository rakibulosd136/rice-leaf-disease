"""[Person B] EfficientNetV2B0 transfer learning."""
from tensorflow import keras
from tensorflow.keras import layers

from .config import IMG_SIZE
from .data import get_augmentation


def build_effnet(num_classes, img_size=IMG_SIZE, weights="imagenet"):
    """Phase 1 model: pretrained base freeze kora, shudhu notun head train hoy.
    Input: 0-255 pixel (EfficientNetV2 nijer bhitor preprocessing kore)."""
    base = keras.applications.EfficientNetV2B0(
        include_top=False, weights=weights, input_shape=(img_size, img_size, 3))
    base.trainable = False

    inputs = keras.Input((img_size, img_size, 3))
    x = get_augmentation()(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="efficientnetv2b0_rice")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def get_backbone(model):
    """Model er bhitore thaka EfficientNet layer."""
    for i, layer in enumerate(model.layers):
        if layer.name.startswith("efficientnet"):
            return i, layer
    raise ValueError("Model e EfficientNet backbone paoa jayni.")


def enable_finetuning(model, n_layers=40, lr=1e-5):
    """Phase 2: base er shesh n_layers unfreeze (BatchNorm bade), chhoto learning rate e train."""
    _, base = get_backbone(model)
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
