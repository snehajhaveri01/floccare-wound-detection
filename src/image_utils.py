from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image


BGRImage = NDArray[np.uint8]


def resolve_project_path(path: Path, project_dir: Path) -> Path:
    """Resolve a user path relative to the project unless it is absolute."""
    return path if path.is_absolute() else project_dir / path


def load_bgr_image(path: Path) -> BGRImage:
    """Load an image as an 8-bit, three-channel OpenCV BGR array."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return image


def to_pil_rgb(image: BGRImage) -> Image.Image:
    """Convert a three-channel OpenCV BGR image to a Pillow RGB image."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a three-channel BGR image")
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def to_bgr_image(image: Image.Image) -> BGRImage:
    """Convert a Pillow image to an 8-bit, three-channel OpenCV BGR array."""
    rgb_image = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)


def save_bgr_image(image: BGRImage, path: Path) -> None:
    """Save a BGR image, creating its parent directory when needed."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a three-channel BGR image")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save image: {path}")


def save_pil_image(image: Image.Image, path: Path) -> None:
    """Save a Pillow image, creating its parent directory when needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)