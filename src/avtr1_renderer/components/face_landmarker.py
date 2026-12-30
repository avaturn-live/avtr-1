# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: LicenseRef-AVTR-1-Community

"""MediaPipe face landmarker for avatar registration.

``MediaPipeLandmarker`` is a callable: HWC RGB image (uint8, or float64 in
``[0, 255]``) in, ``(478, 2)`` landmarks in original-image pixels out. It
raises ``RuntimeError`` when the image has no face. ``source_crop`` turns the
landmarks into the 512 source crop.

It is also a context manager. Call it only inside ``with landmarker:``.
MediaPipe runs on the CPU in one pass with one ``.task`` file.
"""

from __future__ import annotations

from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np


class MediaPipeLandmarker:
    """MediaPipe ``FaceLandmarker`` (CPU, image mode). Returns ``(478, 2)``.

    ``__enter__`` creates the MediaPipe landmarker and ``__exit__`` closes it.
    Exit before interpreter teardown. If MediaPipe's own ``__del__`` closes it
    at teardown, it prints a TypeError traceback.
    """

    def __init__(self, model_path: Path) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        self._vision = vision
        self._options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model_path), delegate=BaseOptions.Delegate.CPU
            ),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
        )
        self._landmarker = None

    def __enter__(self) -> Self:
        if self._landmarker is not None:
            raise RuntimeError("MediaPipeLandmarker is already entered.")
        self._landmarker = self._vision.FaceLandmarker.create_from_options(self._options)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        landmarker, self._landmarker = self._landmarker, None
        if landmarker is not None:
            landmarker.close()

    def __call__(self, img_rgb: np.ndarray) -> np.ndarray:
        import mediapipe as mp

        if self._landmarker is None:
            raise RuntimeError("Call MediaPipeLandmarker inside `with landmarker:`.")
        # MediaPipe takes uint8 only. The loader gives a float64 composite.
        img_u8 = np.ascontiguousarray(np.clip(img_rgb, 0, 255).astype(np.uint8))
        h, w = img_u8.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_u8)
        result = self._landmarker.detect(image)
        if not result.face_landmarks:
            raise RuntimeError("No face detected in source image.")
        # Normalised [0, 1] -> pixels.
        return np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]], dtype=np.float32)


__all__ = ["MediaPipeLandmarker"]
