from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


DEFAULT_BANDAGE_PATH = Path(__file__).resolve().parents[1] / "assets" / "bandage.png"


def _crop_to_visible_pixels(bandage: NDArray[np.uint8]) -> NDArray[np.uint8]:
    alpha = bandage[:, :, 3]
    ys, xs = np.nonzero(alpha)
    if len(xs) == 0:
        raise ValueError("The bandage image is fully transparent.")
    return bandage[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def _rotate_to_match_box(
    bandage: NDArray[np.uint8],
    box_width: int,
    box_height: int,
    angle_degrees: float | None = None,
) -> NDArray[np.uint8]:
    alpha = bandage[:, :, 3]
    ys, xs = np.nonzero(alpha)
    points = np.column_stack((xs, ys)).astype(np.float32)
    covariance = np.cov(points, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    source_angle = float(np.degrees(np.arctan2(direction[1], direction[0])))
    source_angle = (source_angle + 90) % 180 - 90
    if angle_degrees is not None and not math.isfinite(angle_degrees):
        raise ValueError("angle_degrees must be a finite number")
    target_angle = angle_degrees
    if target_angle is None:
        target_angle = 0 if box_width >= box_height else 90
    rotation_angle = source_angle - target_angle

    height, width = bandage.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), rotation_angle, 1)
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    rotated_width = int(np.ceil(height * sine + width * cosine))
    rotated_height = int(np.ceil(height * cosine + width * sine))
    matrix[0, 2] += rotated_width / 2 - width / 2
    matrix[1, 2] += rotated_height / 2 - height / 2

    rotated = cv2.warpAffine(
        bandage,
        matrix,
        (rotated_width, rotated_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return _crop_to_visible_pixels(rotated)


def apply_bandage(
    image: NDArray[np.uint8],
    wound_box: tuple[int, int, int, int],
    bandage_path: str | Path = DEFAULT_BANDAGE_PATH,
    length_scale: float = 1.5,
    angle_degrees: float | None = None,
) -> NDArray[np.uint8]:
    """Blend a BGRA bandage over a wound box, optionally setting its axis angle.

    Positive angles are clockwise from horizontal in image coordinates.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a three-channel BGR image")
    if length_scale <= 0:
        raise ValueError("length_scale must be greater than zero")

    left, top, right, bottom = wound_box
    box_width = right - left
    box_height = bottom - top
    if box_width <= 0 or box_height <= 0:
        raise ValueError("wound_box must have positive width and height")

    bandage = cv2.imread(str(bandage_path), cv2.IMREAD_UNCHANGED)
    if bandage is None:
        raise FileNotFoundError(f"Could not load bandage image: {bandage_path}")
    if bandage.ndim != 3 or bandage.shape[2] != 4:
        raise ValueError("bandage image must have BGRA channels and transparency")

    bandage = _crop_to_visible_pixels(bandage)
    bandage = _rotate_to_match_box(
        bandage, box_width, box_height, angle_degrees=angle_degrees
    )
    target_length = max(box_width, box_height) * length_scale
    resize_scale = target_length / max(bandage.shape[:2])
    new_width = max(1, round(bandage.shape[1] * resize_scale))
    new_height = max(1, round(bandage.shape[0] * resize_scale))
    interpolation = cv2.INTER_AREA if resize_scale < 1 else cv2.INTER_LINEAR
    bandage = cv2.resize(
        bandage, (new_width, new_height), interpolation=interpolation
    )

    image_height, image_width = image.shape[:2]
    center_x = (left + right) // 2
    center_y = (top + bottom) // 2
    overlay_left = center_x - new_width // 2
    overlay_top = center_y - new_height // 2
    image_left = max(0, overlay_left)
    image_top = max(0, overlay_top)
    image_right = min(image_width, overlay_left + new_width)
    image_bottom = min(image_height, overlay_top + new_height)

    if image_left >= image_right or image_top >= image_bottom:
        return image.copy()

    bandage_left = image_left - overlay_left
    bandage_top = image_top - overlay_top
    bandage_right = bandage_left + image_right - image_left
    bandage_bottom = bandage_top + image_bottom - image_top
    patch = bandage[bandage_top:bandage_bottom, bandage_left:bandage_right]

    result = image.copy()
    region = result[image_top:image_bottom, image_left:image_right].astype(np.float32)
    colors = patch[:, :, :3].astype(np.float32)
    alpha = patch[:, :, 3:4].astype(np.float32) / 255
    blended = region * (1 - alpha) + colors * alpha
    result[image_top:image_bottom, image_left:image_right] = np.clip(
        blended, 0, 255
    ).astype(np.uint8)
    return result
