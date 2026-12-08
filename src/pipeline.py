from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from PIL import Image

from src.bandage import DEFAULT_BANDAGE_PATH, apply_bandage
from src.detector import (
    Detection,
    OwlV2Detector,
    suppress_overlapping_detections,
)
from src.image_utils import BGRImage, to_pil_rgb
from src.placement import WoundPlacement, default_target_length


Box = tuple[int, int, int, int]
MAX_BOX_AREA_FRACTION = 0.15
MAX_AUTOMATIC_DETECTIONS = 2
MAX_MANUAL_BOXES = 2


def detect_wounds(
    image: BGRImage, threshold: float
) -> tuple[Image.Image, list[Detection]]:
    """Convert an OpenCV image and run OWLv2 wound detection."""
    pil_image = to_pil_rgb(image)
    detections = OwlV2Detector(threshold=threshold).detect(pil_image)
    return pil_image, detections


def select_automatic_detections(
    detections: Sequence[Detection],
    image_shape: tuple[int, ...],
) -> list[Detection]:
    """Keep up to two high-scoring, non-overlapping, reasonably sized boxes."""
    image_height, image_width = image_shape[:2]
    if image_height <= 0 or image_width <= 0:
        raise ValueError("image dimensions must be positive")
    image_area = image_height * image_width
    candidates = []
    for detection in detections:
        left, top, right, bottom = detection.box
        if not (0 <= left < right <= image_width and 0 <= top < bottom <= image_height):
            raise ValueError(f"Detection box is outside image bounds: {detection.box}")
        box_area = (right - left) * (bottom - top)
        if box_area / image_area <= MAX_BOX_AREA_FRACTION:
            candidates.append(detection)

    non_overlapping = suppress_overlapping_detections(candidates)
    return non_overlapping[:MAX_AUTOMATIC_DETECTIONS]


def create_bandaged_image(
    image: BGRImage,
    boxes: Sequence[Box | WoundPlacement],
    *,
    manual: bool = False,
    bandage_path: str | Path = DEFAULT_BANDAGE_PATH,
    length_scale: float = 1.22,
) -> BGRImage:
    """Apply bandages after validating their image bounds and area."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a three-channel BGR image")
    if not boxes:
        raise ValueError("Select at least one wound box.")
    if manual and len(boxes) > MAX_MANUAL_BOXES:
        raise ValueError(f"Manual placement supports at most {MAX_MANUAL_BOXES} boxes.")

    image_height, image_width = image.shape[:2]
    image_area = image_height * image_width
    placements = []
    for box in boxes:
        if isinstance(box, WoundPlacement):
            placement = box
        else:
            left, top, right, bottom = box
            placement = WoundPlacement(
                box,
                target_length=default_target_length(box, length_scale),
            )
        placements.append(placement)

    for index, placement in enumerate(placements, start=1):
        left, top, right, bottom = placement.box
        if not (0 <= left < right <= image_width and 0 <= top < bottom <= image_height):
            raise ValueError(
                f"Selected box {index} is outside image bounds: "
                f"{(left, top, right, bottom)}"
            )
        box_area = (right - left) * (bottom - top)
        if box_area / image_area > MAX_BOX_AREA_FRACTION:
            raise ValueError(
                f"Selected box {index} covers too much of the image. "
                "Choose a tighter box."
            )

    if not math.isfinite(length_scale) or length_scale <= 0:
        raise ValueError("length_scale must be finite and greater than zero")

    result = image.copy()
    for placement in placements:
        result = apply_bandage(
            result,
            placement.box,
            bandage_path=bandage_path,
            length_scale=length_scale,
            angle_degrees=placement.angle_degrees,
            target_length=placement.target_length,
        )
    return result
