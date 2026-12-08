from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


DEFAULT_BANDAGE_PATH = (
    Path(__file__).resolve().parents[1] / "assets" / "bandage_overlay.png"
)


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
    target_angle = (
        angle_degrees
        if angle_degrees is not None
        else (0 if box_width >= box_height else 90)
    )
    rotation_angle = source_angle - target_angle
    rotation_angle = (rotation_angle + 90) % 180 - 90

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


def _estimate_skin_color(
    image: NDArray[np.uint8], box: tuple[int, int, int, int]
) -> NDArray[np.uint8]:
    """Estimate nearby skin tone from a narrow ring outside the wound box."""
    left, top, right, bottom = box
    box_width = right - left
    box_height = bottom - top
    image_height, image_width = image.shape[:2]
    margin = max(3, min(12, max(box_width, box_height) // 12))
    outer_left = max(0, left - margin)
    outer_top = max(0, top - margin)
    outer_right = min(image_width, right + margin)
    outer_bottom = min(image_height, bottom + margin)

    samples = [
        image[outer_top:top, outer_left:outer_right],
        image[bottom:outer_bottom, outer_left:outer_right],
        image[top:bottom, outer_left:left],
        image[top:bottom, right:outer_right],
    ]
    pixels = [sample.reshape(-1, 3) for sample in samples if sample.size]
    if not pixels:
        return image[(top + bottom) // 2, (left + right) // 2].copy()
    return np.median(np.concatenate(pixels, axis=0), axis=0).astype(np.uint8)


def _adapt_bandage_color(
    bandage: NDArray[np.uint8], skin_color: NDArray[np.uint8]
) -> NDArray[np.uint8]:
    """Shift the bandage's base tone toward nearby skin while keeping detail."""
    alpha = bandage[:, :, 3]
    opaque = alpha > 220
    if not np.any(opaque):
        return bandage

    bandage_lab = cv2.cvtColor(bandage[:, :, :3], cv2.COLOR_BGR2LAB).astype(
        np.float32
    )
    source_tone = np.median(bandage_lab[opaque], axis=0)
    skin_lab = cv2.cvtColor(
        skin_color.reshape(1, 1, 3), cv2.COLOR_BGR2LAB
    ).astype(np.float32)[0, 0]
    adaptation = 0.48
    adapted_tone = source_tone + (skin_lab - source_tone) * adaptation
    bandage_lab = adapted_tone + (bandage_lab - source_tone) * 0.84
    bandage[:, :, :3] = cv2.cvtColor(
        np.clip(bandage_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR
    )
    return bandage


def _curve_and_taper_bandage(
    bandage: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """Add a shallow lengthwise curve and slight end taper to the strip."""
    height, width = bandage.shape[:2]
    if width < 4 or height < 4:
        return bandage

    amplitude = min(3.0, max(1.0, width * 0.012))
    padding = int(np.ceil(amplitude)) + 1
    padded = cv2.copyMakeBorder(
        bandage,
        padding,
        padding,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0, 0),
    )
    padded_height, padded_width = padded.shape[:2]
    x_values = np.arange(padded_width, dtype=np.float32)
    y_values = np.arange(padded_height, dtype=np.float32)
    map_x = np.broadcast_to(x_values[None, :], (padded_height, padded_width)).copy()
    map_y = np.broadcast_to(y_values[:, None], (padded_height, padded_width)).copy()

    progress = x_values / max(1, width - 1)
    curve = amplitude * np.sin(np.pi * progress)
    taper = 0.94 + 0.06 * np.sin(np.pi * progress)
    center_y = (height - 1) / 2 + padding
    map_y = (map_y - center_y - curve[None, :]) / taper[None, :] + center_y
    return cv2.remap(
        padded,
        map_x,
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def apply_bandage(
    image: NDArray[np.uint8],
    wound_box: tuple[int, int, int, int],
    bandage_path: str | Path = DEFAULT_BANDAGE_PATH,
    length_scale: float = 1.22,
    *,
    angle_degrees: float | None = None,
    target_length: float | None = None,
) -> NDArray[np.uint8]:
    """Blend a skin-tinted BGRA bandage over a wound box."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a three-channel BGR image")
    if not math.isfinite(length_scale) or length_scale <= 0:
        raise ValueError("length_scale must be finite and greater than zero")
    if angle_degrees is not None and not math.isfinite(angle_degrees):
        raise ValueError("angle_degrees must be finite")
    if target_length is not None and (
        not math.isfinite(target_length) or target_length <= 0
    ):
        raise ValueError("target_length must be finite and greater than zero")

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
    skin_color = _estimate_skin_color(image, wound_box)
    bandage = _adapt_bandage_color(bandage, skin_color)
    target_angle = (
        angle_degrees
        if angle_degrees is not None
        else (0 if box_width >= box_height else 90)
    )
    bandage = _rotate_to_match_box(
        bandage, box_width, box_height, angle_degrees=0
    )
    source_length = max(bandage.shape[:2])
    target_length = target_length or max(box_width, box_height) * length_scale
    resize_scale = target_length / source_length
    new_width = max(1, round(bandage.shape[1] * resize_scale))
    new_height = max(1, round(bandage.shape[0] * resize_scale))
    interpolation = cv2.INTER_AREA if resize_scale < 1 else cv2.INTER_LINEAR
    bandage = cv2.resize(
        bandage, (new_width, new_height), interpolation=interpolation
    )
    bandage = _curve_and_taper_bandage(bandage)
    bandage = _rotate_to_match_box(
        bandage, box_width, box_height, angle_degrees=target_angle
    )
    new_height, new_width = bandage.shape[:2]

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
    alpha = patch[:, :, 3].astype(np.float32) / 255
    soft_alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=0.9)
    shadow_alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=1.8)
    shadow = np.clip(shadow_alpha - alpha, 0, 1)[:, :, None] * 0.12
    region *= 1 - shadow
    alpha = soft_alpha[:, :, None] * 0.98
    blended = region * (1 - alpha) + colors * alpha
    result[image_top:image_bottom, image_left:image_right] = np.clip(
        blended, 0, 255
    ).astype(np.uint8)
    return result
