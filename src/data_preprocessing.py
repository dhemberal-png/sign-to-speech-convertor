"""Dataset loading and preprocessing utilities for the ASL Alphabet dataset.

This module encapsulates all logic related to preparing the ASL
Alphabet dataset for training and evaluation. It relies on Keras
`ImageDataGenerator` to stream images from disk with optional data
augmentation and a built-in train/validation split.
"""

import os
from typing import Tuple

import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from . import config


def get_data_generators() -> Tuple[ImageDataGenerator, ImageDataGenerator]:
    """Create base training and validation data generators.

    Expects the ASL Alphabet dataset to be organized as::

        data/
          asl_alphabet_train/
            A/
              img1.png
              ...
            B/
            ...

    Returns separate ImageDataGenerator instances for training and
    validation, with data augmentation applied only to the training
    generator.
    """

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=config.VALIDATION_SPLIT,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=config.VALIDATION_SPLIT,
    )

    return train_datagen, val_datagen


def create_train_val_generators(
    batch_size: int | None = None,
):
    """Create Keras DirectoryIterator objects for training and validation.

    The returned generators automatically resize images to the
    configured resolution, convert them to grayscale, and normalize
    pixel intensities. They are used both during training and
    evaluation so that the preprocessing pipeline is consistent.
    """

    if batch_size is None:
        batch_size = config.BATCH_SIZE

    train_datagen, val_datagen = get_data_generators()

    train_gen = train_datagen.flow_from_directory(
        config.DATASET_DIR,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        color_mode="grayscale" if config.IMG_CHANNELS == 1 else "rgb",
        classes=config.CLASSES,
        class_mode="categorical",
        batch_size=batch_size,
        shuffle=True,
        subset="training",
    )

    val_gen = val_datagen.flow_from_directory(
        config.DATASET_DIR,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        color_mode="grayscale" if config.IMG_CHANNELS == 1 else "rgb",
        classes=config.CLASSES,
        class_mode="categorical",
        batch_size=batch_size,
        shuffle=False,
        subset="validation",
    )

    return train_gen, val_gen


def one_hot_encode_labels(labels: np.ndarray) -> np.ndarray:
    """Convert integer class indices to one-hot encoded vectors.

    Although most of the project uses Keras generators (which already
    output one-hot encoded labels), this helper is provided for
    completeness and for any potential extension work that loads
    labels manually.
    """

    return to_categorical(labels, num_classes=config.NUM_CLASSES)
