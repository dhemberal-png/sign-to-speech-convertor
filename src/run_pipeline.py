"""End-to-end pipeline runner for the ASL project.

This script chains together the main offline steps so you can
execute them with a single command:

1. Train the CNN on the ASL Alphabet dataset.
2. Evaluate the trained model on the validation split.
3. Visualize predictions on a small set of sample images.

Usage (from project root):

    python -m src.run_pipeline

Note: Real-time inference (webcam + TTS) remains a separate,
interactive step and can be launched with:

    python -m src.realtime_inference
"""

from __future__ import annotations

from . import config
from . import train as train_module
from . import evaluate as evaluate_module
from . import visualize_predictions as viz_module


def run_pipeline() -> None:
    """Run training, evaluation, and visualization in sequence."""

    # 1. Training
    print("[1/3] Training model...")
    print(f"Using dataset directory: {config.DATASET_DIR}")
    model, history = train_module.train_model()
    print("Training complete.")
    print(f"Best model saved to: {config.DEFAULT_MODEL_PATH}")

    # 2. Evaluation (reloads the best-saved model from disk)
    print("\n[2/3] Evaluating model on validation data...")
    evaluate_module.evaluate_model(model_path=config.DEFAULT_MODEL_PATH)

    # 3. Visualization of predictions on sample images
    print("\n[3/3] Visualizing sample predictions...")
    viz_module.visualize_predictions(num_per_class=3)
    print("Pipeline finished.")


def main() -> None:
    run_pipeline()


if __name__ == "__main__":
    main()
