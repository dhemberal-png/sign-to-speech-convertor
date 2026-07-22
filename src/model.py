"""Definition of the convolutional neural network for ASL recognition.

This module contains the CNN architecture used to classify ASL
alphabet hand gestures from preprocessed images. The design includes
multiple convolutional and max-pooling layers, followed by fully
connected layers and a softmax output layer for multi-class
classification over 26 letters.
"""

from tensorflow.keras import layers, models, optimizers

from . import config


def build_asl_cnn_model() -> models.Model:
    """Build and compile the CNN model for ASL alphabet classification.

    The architecture consists of:
    - Convolutional layers with ReLU activation for feature extraction.
    - MaxPooling layers for spatial down-sampling.
    - A Flatten layer to convert feature maps into a dense vector.
    - Dense layers to learn high-level representations.
    - A final Dense layer with softmax activation to output class
      probabilities over the 26 ASL alphabet letters defined in
      ``config.CLASSES``.
    """

    input_shape = (config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)

    model = models.Sequential()

    # Block 1
    model.add(
        layers.Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same",
            input_shape=input_shape,
        )
    )
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # Flatten and Dense layers
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(config.NUM_CLASSES, activation="softmax"))

    optimizer = optimizers.Adam()
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
