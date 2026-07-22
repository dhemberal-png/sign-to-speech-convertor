"""Central configuration for paths, image settings, and hyperparameters.

This module defines the directory structure (dataset, processed data,
and model output), the image size used for training and inference, and
the key training hyperparameters. Adjust `DATASET_DIR` to point to the
location where the ASL Alphabet dataset is stored on your system.
"""

import os


# Base configuration for paths and training
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Original ASL Alphabet image dataset (A–Z folders)
ASL_ALPHABET_DIR = os.path.join(
	BASE_DIR,
	"data",
	"asl_alphabet_train",
	"asl_alphabet_train",
)

# Optional: directory containing frames extracted from the WLASL-2000
# video dataset, organized as one subfolder per word label. This is
# what the project should point to after you preprocess WLASL videos
# into images.
WLASL_FRAMES_DIR = os.path.join(BASE_DIR, "data", "wlasl2000_frames")

# Select which dataset to use for training/inference by setting
# DATASET_DIR. To fall back to the original ASL Alphabet dataset,
# change this to ASL_ALPHABET_DIR.
DATASET_DIR = WLASL_FRAMES_DIR

# Directory to store preprocessed NumPy arrays (optional caching)
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

# Directory to save trained models
MODELS_DIR = os.path.join(BASE_DIR, "models")
DEFAULT_MODEL_PATH = os.path.join(MODELS_DIR, "asl_alphabet_cnn.h5")

# Image settings (ASL Alphabet images are 200x200, but we downscale
# to 64x64 to reduce computational cost while preserving key features.)
IMG_HEIGHT = 64
IMG_WIDTH = 64
IMG_CHANNELS = 1  # use grayscale to reduce complexity

# Training hyperparameters
BATCH_SIZE = 64
EPOCHS = 20
VALIDATION_SPLIT = 0.2
RANDOM_STATE = 42

# Default classes for the original ASL alphabet dataset (A–Z).
_DEFAULT_CLASSES = [
	"A","B","C","D","E","F","G","H","I","J","K","L","M",
	"N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
]


def _discover_classes_from_directory(dataset_dir: str):
	"""Infer class labels from subdirectories, if available.

	If the directory does not exist or contains no subfolders, an
	empty list is returned and callers can fall back to defaults.
	"""

	if not os.path.isdir(dataset_dir):
		return []

	classes = [
		d
		for d in os.listdir(dataset_dir)
		if os.path.isdir(os.path.join(dataset_dir, d))
	]
	return sorted(classes)


# Classes to use for training and inference. For WLASL-2000 frames we
# expect one subfolder per word label, so we attempt to discover
# classes from DATASET_DIR. If that fails (e.g., directory missing),
# we fall back to the original A–Z alphabet set.
_discovered_classes = _discover_classes_from_directory(DATASET_DIR)
if _discovered_classes:
	CLASSES = _discovered_classes
else:
	CLASSES = _DEFAULT_CLASSES

NUM_CLASSES = len(CLASSES)


def ensure_directories() -> None:
	"""Create required output directories if they do not already exist."""

	os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
	os.makedirs(MODELS_DIR, exist_ok=True)
