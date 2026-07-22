"""Helper script to visualize ASL model predictions on sample images.

This utility loads the trained CNN model, selects a small number of
sample images from the ASL Alphabet dataset, runs predictions, and
displays the images with predicted and true labels. It is useful for
qualitative analysis and for including figures in a university report.

Usage (from project root):

	python -m src.visualize_predictions --num-images-per-class 3
"""

from __future__ import annotations

import argparse
import os
import random
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import load_model

from . import config


def load_trained_model(model_path: str | None = None):
	"""Load the trained ASL CNN model from disk."""

	if model_path is None:
		model_path = config.DEFAULT_MODEL_PATH
	if not os.path.exists(model_path):
		raise FileNotFoundError(
			f"Model file not found at {model_path}. Train the model first using src.train."
		)
	return load_model(model_path)


def collect_sample_images(num_per_class: int) -> List[Tuple[str, str]]:
	"""Collect paths to a small set of sample images.

	Returns a list of (image_path, true_label) pairs.
	"""

	samples: List[Tuple[str, str]] = []

	for label in config.CLASSES:
		class_dir = os.path.join(config.DATASET_DIR, label)
		if not os.path.isdir(class_dir):
			continue

		all_files = [
			os.path.join(class_dir, f)
			for f in os.listdir(class_dir)
			if f.lower().endswith((".jpg", ".jpeg", ".png"))
		]
		if not all_files:
			continue

		chosen = random.sample(all_files, min(num_per_class, len(all_files)))
		for path in chosen:
			samples.append((path, label))

	random.shuffle(samples)
	return samples


def preprocess_image(path: str) -> np.ndarray:
	"""Preprocess a single image file into model input format."""

	img_bgr = cv2.imread(path)
	if img_bgr is None:
		raise ValueError(f"Could not read image: {path}")

	gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
	resized = cv2.resize(
		gray,
		(config.IMG_WIDTH, config.IMG_HEIGHT),
		interpolation=cv2.INTER_AREA,
	)
	norm = resized.astype("float32") / 255.0
	norm = np.expand_dims(norm, axis=-1)
	norm = np.expand_dims(norm, axis=0)
	return norm


def visualize_predictions(num_per_class: int = 3) -> None:
	"""Visualize model predictions on a grid of sample images."""

	model = load_trained_model()
	samples = collect_sample_images(num_per_class)

	if not samples:
		print("No sample images found. Check DATASET_DIR and dataset structure.")
		return

	num_images = len(samples)
	cols = min(6, num_images)
	rows = int(np.ceil(num_images / cols))

	plt.figure(figsize=(3 * cols, 3 * rows))

	for idx, (img_path, true_label) in enumerate(samples, start=1):
		try:
			x = preprocess_image(img_path)
			preds = model.predict(x, verbose=0)[0]
			pred_idx = int(np.argmax(preds))
			pred_label = config.CLASSES[pred_idx]
			confidence = float(preds[pred_idx])

			# Load original image for visualization
			img_bgr = cv2.imread(img_path)
			img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

			plt.subplot(rows, cols, idx)
			plt.imshow(img_rgb)
			plt.axis("off")
			plt.title(
				f"True: {true_label}\nPred: {pred_label} ({confidence:.2f})",
				fontsize=9,
			)
		except Exception as exc:  # keep visualization running even if one fails
			print(f"Skipping {img_path}: {exc}")

	plt.tight_layout()
	plt.show()


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description=(
			"Visualize predictions of the ASL CNN model on sample dataset images."
		)
	)
	parser.add_argument(
		"--num-images-per-class",
		type=int,
		default=3,
		help="Number of images to sample per class (default: 3)",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	print(
		"Visualizing predictions with",
		args.num_images_per_class,
		"images per class...",
	)
	visualize_predictions(num_per_class=args.num_images_per_class)


if __name__ == "__main__":
	main()
