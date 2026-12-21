"""Seq2Point CNN architecture as defined in Zhang et al. (2018) and D'Incecco et al. (2020)."""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def build_seq2point_cnn(window_size: int = 599, learning_rate: float = 1e-3) -> tf.keras.Model:
    """Build the 5-layer Conv1D + 2-layer Dense seq2point CNN.

    Args:
        window_size: Number of aggregate power samples in the input window (default 599).
        learning_rate: Learning rate for the Adam optimiser.

    Returns:
        Compiled Keras model.
    """
    model = models.Sequential(name="seq2point_cnn")

    # Input layer
    model.add(layers.Input(shape=(window_size, 1)))

    # 5 Convolutional layers: filters=[30, 30, 40, 50, 50], kernels=[10, 8, 6, 5, 5]
    model.add(layers.Conv1D(filters=30, kernel_size=10, strides=1, padding="same", activation="relu", name="conv1"))
    model.add(layers.Conv1D(filters=30, kernel_size=8, strides=1, padding="same", activation="relu", name="conv2"))
    model.add(layers.Conv1D(filters=40, kernel_size=6, strides=1, padding="same", activation="relu", name="conv3"))
    model.add(layers.Conv1D(filters=50, kernel_size=5, strides=1, padding="same", activation="relu", name="conv4"))
    model.add(layers.Conv1D(filters=50, kernel_size=5, strides=1, padding="same", activation="relu", name="conv5"))

    # Flatten & Fully Connected layers
    model.add(layers.Flatten(name="flatten"))
    model.add(layers.Dense(1024, activation="relu", name="dense1"))
    model.add(layers.Dense(1024, activation="relu", name="dense2"))

    # Output layer predicting midpoint appliance power
    model.add(layers.Dense(1, activation="linear", name="output"))

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model
