"""Evaluation script for the trained ASL Alphabet CNN model.

Usage (from project root):

	python -m src.evaluate
"""

from tensorflow.keras.models import load_model

from . import config
from .data_preprocessing import create_train_val_generators


def evaluate_model(model_path: str | None = None) -> None:
	if model_path is None:
		model_path = config.DEFAULT_MODEL_PATH

	print(f"Loading model from: {model_path}")
	model = load_model(model_path)

	_, val_gen = create_train_val_generators()

	print("Evaluating on validation data...")
	loss, acc = model.evaluate(val_gen, verbose=1)
	print(f"Validation loss: {loss:.4f}")
	print(f"Validation accuracy: {acc:.4f}")


def main():
	evaluate_model()


if __name__ == "__main__":
	main()
