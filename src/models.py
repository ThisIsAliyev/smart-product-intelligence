"""
src/models.py — reusable Keras model builders.

Every deep model used in the project is constructed here so notebooks stay thin
and milestones don't duplicate architecture code (CLAUDE.md rule #5).

Note (CLAUDE.md rule #4): transfer/transformer models load PRETRAINED weights
and fine-tune only — nothing large is trained from scratch.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# --------------------------------------------------------------------------- #
# M1 — Tabular MLP
# --------------------------------------------------------------------------- #
def build_mlp(input_dim: int, output_dim: int = 1, task: str = "regression") -> keras.Model:
    """3-layer MLP with BatchNorm + Dropout for tabular features.

    task="regression" -> linear output + MSE loss.
    task="classification" -> softmax output + sparse categorical crossentropy.
    """
    inputs = keras.Input(shape=(input_dim,), name="features")
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)

    if task == "regression":
        outputs = layers.Dense(output_dim, activation="linear")(x)
        loss, metrics = "mse", [keras.metrics.RootMeanSquaredError(name="rmse"), "mae"]
    else:
        outputs = layers.Dense(output_dim, activation="softmax")(x)
        loss, metrics = "sparse_categorical_crossentropy", ["accuracy"]

    model = keras.Model(inputs, outputs, name=f"tabular_mlp_{task}")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss, metrics=metrics)
    return model


# --------------------------------------------------------------------------- #
# M2 — Computer Vision
# --------------------------------------------------------------------------- #
def build_cnn(num_classes: int, img_size: int = 224) -> keras.Model:
    """Small CNN from scratch: 3 conv blocks -> GAP -> Dense."""
    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = inputs
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="cnn_scratch")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_transfer_model(num_classes: int, backbone: str = "MobileNetV2",
                         img_size: int = 224, fine_tune: bool = False) -> keras.Model:
    """Transfer-learning classifier on a pretrained ImageNet backbone.

    fine_tune=False -> frozen backbone (feature extraction).
    fine_tune=True  -> unfreeze top layers for fine-tuning (use a low LR).
    """
    if backbone == "MobileNetV2":
        base = keras.applications.MobileNetV2(
            input_shape=(img_size, img_size, 3), include_top=False, weights="imagenet")
        preprocess = keras.applications.mobilenet_v2.preprocess_input
    elif backbone == "ResNet50":
        base = keras.applications.ResNet50(
            input_shape=(img_size, img_size, 3), include_top=False, weights="imagenet")
        preprocess = keras.applications.resnet50.preprocess_input
    else:
        raise ValueError(f"unsupported backbone: {backbone}")

    base.trainable = fine_tune
    if fine_tune:
        # Only unfreeze the top ~20% of layers; keep early features frozen.
        cutoff = int(len(base.layers) * 0.8)
        for layer in base.layers[:cutoff]:
            layer.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = preprocess(inputs * 255.0)  # dataset is already scaled to [0,1]
    x = base(x, training=fine_tune)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    lr = 1e-5 if fine_tune else 1e-3
    model = keras.Model(inputs, outputs, name=f"transfer_{backbone}")
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# --------------------------------------------------------------------------- #
# M3 — Text classifier (Keras embedding model)
# --------------------------------------------------------------------------- #
def build_text_classifier(vocab_size: int, num_classes: int,
                          embed_dim: int = 64, max_len: int | None = None) -> keras.Model:
    """Embedding -> GlobalAveragePooling -> Dense text classifier.

    Pair with a keras.layers.TextVectorization layer (fit on train text) that
    maps raw strings to int sequences before this model.
    """
    inputs = keras.Input(shape=(max_len,), dtype="int32", name="tokens")
    x = layers.Embedding(vocab_size, embed_dim, mask_zero=True)(inputs)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="text_classifier")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
