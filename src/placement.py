from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.image_utils import BGRImage


Box = tuple[int, int, int, int]
COMPACT_COVERAGE_SCALE = 1.22
ELONGATED_COVERAGE_SCALE = 1.0


@dataclass(frozen=True)
class WoundPlacement:
    """Refined overlay geometry for one wound candidate."""

    box: Box
    target_length: float
    angle_degrees: float | None = None


def default_target_length(
    box: Box, compact_scale: float = COMPACT_COVERAGE_SCALE
) -> float:
    """Add coverage for compact wounds without overgrowing long narrow ones."""
    left, top, right, bottom = box
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        raise ValueError("box must have positive width and height")
    aspect_ratio = max(width, height) / min(width, height)
    scale = (
        compact_scale
        if aspect_ratio < 1.8
        else min(compact_scale, ELONGATED_COVERAGE_SCALE)
    )
    return max(width, height) * scale


def estimate_wound_placement(image: BGRImage, box: Box) -> WoundPlacement:
    """Tighten elongated red candidates and estimate their dominant direction.

    OWLv2 boxes can include substantial surrounding arm area. Local color and
    brightness contrast helps locate an elongated mark inside a broad box. If
    the pixels do not form a reliable elongated region, retain the detector box
    and add a modest coverage margin.
    """
    left, top, right, bottom = box
    box_width = right - left
    box_height = bottom - top
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a three-channel BGR image")
    image_height, image_width = image.shape[:2]
    if not (0 <= left < right <= image_width and 0 <= top < bottom <= image_height):
        raise ValueError(f"box is outside image bounds: {box}")
    fallback = WoundPlacement(box=box, target_length=default_target_length(box))
    if box_width < 12 or box_height < 12:
        return fallback

    crop = image[top:bottom, left:right]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sigma_x = max(2.0, box_width / 14)
    sigma_y = max(2.0, box_height / 20)
    local_a = cv2.GaussianBlur(lab[:, :, 1], (0, 0), sigma_x, sigma_y)
    local_l = cv2.GaussianBlur(lab[:, :, 0], (0, 0), sigma_x, sigma_y)
    delta_a = lab[:, :, 1] - local_a
    delta_l = local_l - lab[:, :, 0]

    red_excess = crop[:, :, 2].astype(np.float32) - crop[:, :, 1].astype(
        np.float32
    )
    local_red = cv2.GaussianBlur(red_excess, (0, 0), sigma_x, sigma_y)
    delta_red = red_excess - local_red
    saturation = hsv[:, :, 1]
    mask = (
        ((delta_a > 3) & (saturation > 20))
        | ((delta_l > 18) & (delta_a > 0) & (saturation > 25))
        | ((delta_red > 5) & (saturation > 30))
    ).astype(np.uint8)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5)),
    )

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    minimum_area = max(20, round(box_width * box_height * 0.04))
    components = [
        index
        for index in range(1, component_count)
        if minimum_area <= stats[index, cv2.CC_STAT_AREA] <= box_width * box_height * 0.4
    ]
    if not components:
        return fallback

    component = max(components, key=lambda index: stats[index, cv2.CC_STAT_AREA])
    y_coords, x_coords = np.where(labels == component)
    points = np.column_stack((x_coords, y_coords)).astype(np.float32)
    if len(points) < 2:
        return fallback

    center = points.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(points, rowvar=False))
    major_index = int(np.argmax(eigenvalues))
    minor_index = 1 - major_index
    if eigenvalues[minor_index] <= 0:
        return fallback
    elongation = eigenvalues[major_index] / eigenvalues[minor_index]
    if elongation < 1.6:
        return fallback

    direction = eigenvectors[:, major_index]
    angle = float(np.degrees(np.arctan2(direction[1], direction[0])))
    angle = (angle + 90) % 180 - 90
    centered_points = points - center
    projections = (
        centered_points[:, 0] * direction[0]
        + centered_points[:, 1] * direction[1]
    )
    wound_length = float(
        np.percentile(projections, 98) - np.percentile(projections, 2)
    )
    if wound_length < 12:
        return fallback

    x = int(stats[component, cv2.CC_STAT_LEFT]) + left
    y = int(stats[component, cv2.CC_STAT_TOP]) + top
    width = int(stats[component, cv2.CC_STAT_WIDTH])
    height = int(stats[component, cv2.CC_STAT_HEIGHT])
    padding = max(4, round(max(width, height) * 0.08))
    image_height, image_width = image.shape[:2]
    refined_box = (
        max(0, x - padding),
        max(0, y - padding),
        min(image_width, x + width + padding),
        min(image_height, y + height + padding),
    )
    target_length = max(24.0, wound_length * 1.22)
    return WoundPlacement(refined_box, target_length, angle)
