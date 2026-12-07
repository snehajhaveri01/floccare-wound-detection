from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from PIL import Image

from src.bandage import DEFAULT_BANDAGE_PATH, apply_bandage
from src.detector import Detection, OwlV2Detector
from src.image_utils import BGRImage, to_pil_rgb


Box = tuple[int, int, int, int]
MAX_AUTOMATIC_BOX_FRACTION = 0.35


def detect_wounds(
    image: BGRImage, threshold: float
) -> tuple[Image.Image, list[Detection]]:
    """Convert an OpenCV image and run OWLv2 wound detection."""
    pil_image = to_pil_rgb(image)
    detections = OwlV2Detector(threshold=threshold).detect(pil_image)
    return pil_image, detections


def create_bandaged_image(
    image: BGRImage,
    boxes: Sequence[Box],
    *,
    manual: bool = False,
    angles: Sequence[float | None] | None = None,
    bandage_path: str | Path = DEFAULT_BANDAGE_PATH,
    length_scale: float = 1.5,
) -> BGRImage:
    """Apply bandages, rejecting overly broad model boxes that size badly."""
    if not boxes:
        raise ValueError("Select at least one wound box.")
    if angles is None:
        selected_angles = [None] * len(boxes)
    else:
        if len(angles) != len(boxes):
            raise ValueError("Provide one angle per selected wound box.")
        selected_angles = list(angles)
        if any(
            angle is not None and not math.isfinite(angle)
            for angle in selected_angles
        ):
            raise ValueError("Angles must be finite numbers or None.")

    if not manual:
        image_height, image_width = image.shape[:2]
        max_box_size = min(image_height, image_width) * MAX_AUTOMATIC_BOX_FRACTION
        for index, (left, top, right, bottom) in enumerate(boxes, start=1):
            box_width = right - left
            box_height = bottom - top
            if max(box_width, box_height) > max_box_size:
                raise ValueError(
                    f"Selected box {index} is too broad to size a bandage reliably "
                    f"({box_width}x{box_height} px). Choose 'm' and draw a tight "
                    "box around the wound instead."
                )

    result = image.copy()
    for box, angle in zip(boxes, selected_angles):
        result = apply_bandage(
            result,
            box,
            bandage_path=bandage_path,
            length_scale=length_scale,
            angle_degrees=angle,
        )
    return result