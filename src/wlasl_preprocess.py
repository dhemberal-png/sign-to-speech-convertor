"""Preprocessing utilities for the WLASL-2000 Resized video dataset.

This script converts WLASL videos into a folder-of-images layout that is
compatible with the existing training pipeline, which expects a directory
structure like::

    data/
      wlasl2000_frames/
        HELLO/
          <video_id>_frame.jpg
        THANK_YOU/
          <video_id>_frame.jpg
        ...

Usage (from project root, virtual environment activated)::

    python -m src.wlasl_preprocess

Notes
-----
- This script assumes you have extracted the WLASL-2000 Resized archive
  under ``data/WLASL2000_resized`` and that it contains:

    - ``WLASL_v0.3.json``: annotations with "gloss" and "instances".
    - ``videos/``: a folder with MP4 files named by ``video_id``.

- If your paths or JSON keys differ, adjust the constants and the
  ``_iter_video_entries`` function below accordingly.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Iterable, List

import cv2
from tqdm import tqdm

from . import config


# Root directory where the raw WLASL-2000 Resized data is stored.
WLASL_ROOT = os.path.join(config.BASE_DIR, "data", "WLASL2000_resized")

# Path to the JSON annotation file (glosses and video instances).
ANNOTATIONS_PATH = os.path.join(WLASL_ROOT, "WLASL_v0.3.json")

# Directory containing the MP4 video files. Each file is typically
# named by its "video_id" from the JSON (e.g., 12345.mp4).
VIDEOS_DIR = os.path.join(WLASL_ROOT, "videos")

# Output directory for extracted frames, organized by gloss/word.
OUTPUT_FRAMES_DIR = config.WLASL_FRAMES_DIR


@dataclass
class VideoEntry:
	"""Minimal information needed to extract a frame from a video."""

	gloss: str
	video_id: str


def _iter_video_entries() -> Iterable[VideoEntry]:
	"""Yield ``VideoEntry`` items based on the WLASL JSON annotations.

	This function is written defensively so that minor variations in the
	JSON structure (e.g., different key names) can be handled with small
	manual tweaks rather than a full rewrite.
	"""

	if not os.path.isfile(ANNOTATIONS_PATH):
		raise FileNotFoundError(
			f"Annotation file not found: {ANNOTATIONS_PATH}. "
			"Adjust ANNOTATIONS_PATH in src.wlasl_preprocess if needed."
		)

	with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as f:
		data = json.load(f)

	# The typical WLASL JSON structure is a list of entries, where each
	# entry contains a "gloss" (word label) and an "instances" list with
	# one or more objects that include a "video_id" field.
	for entry in data:
		gloss = entry.get("gloss") or entry.get("label")
		if not gloss:
			continue

		instances: List[dict] = entry.get("instances", [])
		for inst in instances:
			video_id = inst.get("video_id") or inst.get("video")
			if not video_id:
				continue

			yield VideoEntry(gloss=gloss, video_id=str(video_id))


def _extract_middle_frame(video_path: str):
	"""Return the middle frame of a video as a BGR image, or ``None``.

	The calling code is responsible for saving or resizing the frame.
	"""

	cap = cv2.VideoCapture(video_path)
	if not cap.isOpened():
		return None

	frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
	if frame_count <= 0:
		cap.release()
		return None

	middle_idx = frame_count // 2
	cap.set(cv2.CAP_PROP_POS_FRAMES, middle_idx)
	ok, frame = cap.read()
	cap.release()

	if not ok or frame is None:
		return None

	return frame


def main() -> None:
	os.makedirs(OUTPUT_FRAMES_DIR, exist_ok=True)

	entries = list(_iter_video_entries())
	print(f"Found {len(entries)} annotated video instances.")

	for entry in tqdm(entries, desc="Extracting frames"):
		video_filename = f"{entry.video_id}.mp4"
		video_path = os.path.join(VIDEOS_DIR, video_filename)
		if not os.path.isfile(video_path):
			# Skip missing videos but continue processing the rest.
			continue

		frame = _extract_middle_frame(video_path)
		if frame is None:
			continue

		# Ensure one folder per gloss/word label.
		label_dir = os.path.join(OUTPUT_FRAMES_DIR, entry.gloss)
		os.makedirs(label_dir, exist_ok=True)

		out_name = f"{entry.video_id}.jpg"
		out_path = os.path.join(label_dir, out_name)

		# Optionally, resize frame to match the model's expected input
		# size. This keeps preprocessing consistent with training.
		resized = cv2.resize(frame, (config.IMG_WIDTH, config.IMG_HEIGHT))
		cv2.imwrite(out_path, resized)

	print("Frame extraction complete.")
	print(f"Frames saved under: {OUTPUT_FRAMES_DIR}")


if __name__ == "__main__":
	main()
