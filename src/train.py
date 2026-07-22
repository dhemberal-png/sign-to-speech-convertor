"""Training script for ASL Alphabet CNN model.

Usage (from project root):

	python -m src.train
"""

import os

from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from . import config
from .data_preprocessing import create_train_val_generators
from .model import build_asl_cnn_model


def train_model():
	config.ensure_directories()

	train_gen, val_gen = create_train_val_generators()

	model = build_asl_cnn_model()

	checkpoint_cb = ModelCheckpoint(
		filepath=config.DEFAULT_MODEL_PATH,
		monitor="val_accuracy",
		save_best_only=True,
		verbose=1,
	)

	early_stopping_cb = EarlyStopping(
		monitor="val_loss",
		patience=3,
		restore_best_weights=True,
		verbose=1,
	)

	history = model.fit(
		train_gen,
		epochs=config.EPOCHS,
		validation_data=val_gen,
		callbacks=[checkpoint_cb, early_stopping_cb],
	)

	return model, history


def main():
	print("Training ASL Alphabet CNN model...")
	print(f"Dataset directory: {config.DATASET_DIR}")
	model, _ = train_model()
	print("Training finished.")
	print(f"Best model saved to: {config.DEFAULT_MODEL_PATH}")


if __name__ == "__main__":
	main()
