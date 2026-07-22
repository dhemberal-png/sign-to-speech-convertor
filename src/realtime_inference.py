"""Real-time ASL alphabet recognition with webcam and TTS.

Pipeline:
Camera Input → Central ROI Crop →
CNN Prediction → Text Overlay → Speech Output (pyttsx3)

Usage (from project root):

    python -m src.realtime_inference
"""

from __future__ import annotations

import time
from typing import Tuple

import cv2
import numpy as np
import pyttsx3
from tensorflow.keras.models import load_model

from . import config


def init_tts_engine() -> pyttsx3.Engine:
    engine = pyttsx3.init()
    engine.setProperty("rate", 160)
    engine.setProperty("volume", 1.0)
    return engine


def speak_letter(engine: pyttsx3.Engine, letter: str) -> None:
    engine.say(letter)
    engine.runAndWait()


def load_trained_model(model_path: str | None = None):
    if model_path is None:
        model_path = config.DEFAULT_MODEL_PATH
    print(f"Loading trained model from: {model_path}")
    model = load_model(model_path)
    return model


def preprocess_roi(frame, bbox: Tuple[int, int, int, int]) -> np.ndarray | None:
    """Crop ROI from frame and preprocess for model prediction."""

    x_min, y_min, x_max, y_max = bbox
    roi = frame[y_min:y_max, x_min:x_max]
    if roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(
        gray,
        (config.IMG_WIDTH, config.IMG_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    norm = resized.astype("float32") / 255.0
    norm = np.expand_dims(norm, axis=-1)  # add channel
    norm = np.expand_dims(norm, axis=0)   # add batch
    return norm


def main() -> None:
    model = load_trained_model()
    tts_engine = init_tts_engine()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    last_letter: str | None = None
    last_spoken_time = 0.0
    min_confidence = 0.7
    speak_cooldown = 1.5  # seconds between accepted letters

    # Accumulated text from recognized letters.
    text_buffer: str = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # mirror image
        frame_height, frame_width, _ = frame.shape

        # Use a central square region as the ROI where the user places their hand.
        roi_size = min(frame_width, frame_height) // 2
        x_center = frame_width // 2
        y_center = frame_height // 2
        x_min = x_center - roi_size // 2
        y_min = y_center - roi_size // 2
        x_max = x_min + roi_size
        y_max = y_min + roi_size

        # Ensure ROI stays within frame bounds.
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(frame_width - 1, x_max)
        y_max = min(frame_height - 1, y_max)

        bbox = (x_min, y_min, x_max, y_max)
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        predicted_letter = "-"
        roi_input = preprocess_roi(frame, bbox)
        if roi_input is not None:
            preds = model.predict(roi_input, verbose=0)[0]
            best_idx = int(np.argmax(preds))
            confidence = float(preds[best_idx])
            predicted_letter = config.CLASSES[best_idx]

            if confidence >= min_confidence:
                now = time.time()
                if (
                    predicted_letter != last_letter
                    and now - last_spoken_time > speak_cooldown
                ):
                    # Append stable, confident letter to the text buffer
                    text_buffer += predicted_letter
                    last_letter = predicted_letter
                    last_spoken_time = now

        cv2.putText(
            frame,
            f"Letter: {predicted_letter}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Show the accumulated text buffer below.
        cv2.putText(
            frame,
            f"Text: {text_buffer}",
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Real-Time ASL to Speech", frame)

        key = cv2.waitKey(1) & 0xFF

        # Controls:
        #   q  -> quit
        #   space -> add a space to the buffer
        #   b  -> backspace (remove last character)
        #   c  -> clear buffer
        #   s  -> speak the whole buffer as a sentence
        if key == ord("q"):
            break
        elif key == ord(" "):
            text_buffer += " "
        elif key == ord("b"):
            text_buffer = text_buffer[:-1]
        elif key == ord("c"):
            text_buffer = ""
        elif key == ord("s") and text_buffer.strip():
            speak_letter(tts_engine, text_buffer)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
