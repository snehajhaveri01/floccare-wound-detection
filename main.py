from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2

from src.detector import draw_detections
from src.image_utils import (
    load_bgr_image,
    resolve_project_path,
    save_bgr_image,
    save_pil_image,
    to_bgr_image,
)
from src.pipeline import create_bandaged_image, detect_wounds

PROJECT_DIR = Path(__file__).resolve().parent


def prompt_for_angles(box_count: int) -> list[float | None]:
    """Ask for optional clockwise angles for manually selected wound boxes."""
    angles: list[float | None] = []
    for index in range(1, box_count + 1):
        while True:
            value = input(
                f"Angle for manual box {index}, clockwise from horizontal "
                "(degrees; Enter for box-based angle): "
            ).strip()
            if not value:
                angles.append(None)
                break
            try:
                angle = float(value)
            except ValueError:
                print("Enter a number of degrees, or press Enter for the default.")
                continue
            if not math.isfinite(angle):
                print("Angle must be a finite number.")
                continue
            angles.append(angle)
            break
    return angles


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect wound candidates and place a digital bandage."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("data/input/wound1.png"),
        help="Image path, relative to the project folder or an absolute path.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Minimum OWLv2 score to show as a candidate (0 to 1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Where to save the bandaged image.",
    )
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    image_path = resolve_project_path(args.image, PROJECT_DIR)
    try:
        image = load_bgr_image(image_path)
    except FileNotFoundError as error:
        parser.error(str(error))

    height, width, channels = image.shape
    print(f"Image loaded: {image_path}")
    print(f"Width: {width}, height: {height}, channels: {channels}")

    pil_image, detections = detect_wounds(image, threshold=args.threshold)
    if not detections:
        print(
            f"\nNo candidates met threshold {args.threshold:.2f}. "
            "You can still draw wound boxes manually."
        )
    else:
        print(f"\nCandidates at threshold {args.threshold:.2f}:")
    for index, detection in enumerate(detections, start=1):
        print(
            f"{index}. {detection.prompt} "
            f"(score={detection.score:.3f}, box={detection.box})"
        )

    preview = draw_detections(pil_image, detections)
    detections_path = (
        PROJECT_DIR / "data" / "detections" / f"{image_path.stem}_detections.png"
    )
    save_pil_image(preview, detections_path)
    print(f"Detection preview saved to: {detections_path}")

    preview_bgr = to_bgr_image(preview)
    try:
        cv2.imshow("Review detections, then choose a candidate in the terminal", preview_bgr)
        cv2.waitKey(0)
    finally:
        cv2.destroyAllWindows()

    while True:
        if detections:
            prompt = (
                f"Choose candidate number(s) (1-{len(detections)}), m to draw "
                "wound box(es), or q to cancel: "
            )
        else:
            prompt = "No candidates available; enter m to draw wound boxes or q to cancel: "
        choice = input(prompt).strip()
        if choice.lower() == "q":
            print("Bandage placement cancelled.")
            return

        manual_selection = False
        if choice.lower() == "m":
            manual_selection = True
            regions = cv2.selectROIs(
                "Draw a tight box around each wound, then press Enter",
                image,
                showCrosshair=True,
                fromCenter=False,
            )
            cv2.destroyAllWindows()
            selected_boxes = [
                (int(x), int(y), int(x + box_width), int(y + box_height))
                for x, y, box_width, box_height in regions
                if box_width > 0 and box_height > 0
            ]
            if not selected_boxes:
                print("No wound boxes selected; bandage placement cancelled.")
                return
            selection_labels = [
                f"Manual wound box {index}"
                for index in range(1, len(selected_boxes) + 1)
            ]
            selected_angles = prompt_for_angles(len(selected_boxes))
        else:
            if not detections:
                print("No candidates are available. Enter m to draw boxes, or q.")
                continue
            try:
                candidate_indices = [
                    int(part.strip()) for part in choice.split(",")
                ]
            except ValueError:
                print("Enter candidate numbers separated by commas, or q.")
                continue
            if not candidate_indices or any(
                index < 1 or index > len(detections) for index in candidate_indices
            ):
                print(f"Choose candidate numbers from 1 to {len(detections)}.")
                continue
            candidate_indices = list(dict.fromkeys(candidate_indices))
            selected_detections = [
                detections[index - 1] for index in candidate_indices
            ]
            selected_boxes = [detection.box for detection in selected_detections]
            selection_labels = [
                f"Candidate {index}: {detection.prompt} ({detection.score:.3f})"
                for index, detection in zip(candidate_indices, selected_detections)
            ]
            selected_angles = [None] * len(selected_boxes)

        try:
            result = create_bandaged_image(
                image,
                selected_boxes,
                manual=manual_selection,
                angles=selected_angles,
            )
        except ValueError as error:
            print(error)
            continue
        break

    output_path = args.output
    if output_path is None:
        output_path = PROJECT_DIR / "data" / "output" / f"{image_path.stem}_bandaged.png"
    elif not output_path.is_absolute():
        output_path = PROJECT_DIR / output_path
    save_bgr_image(result, output_path)

    for label in selection_labels:
        print(f"Applied bandage to {label}.")
    print(f"Bandaged image saved to: {output_path}")
    cv2.imshow("Bandage result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()