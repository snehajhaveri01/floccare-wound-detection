import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.bandage import apply_bandage
from src.detector import OwlV2Detector, draw_detections

PROJECT_DIR = Path(__file__).resolve().parent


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

    image_path = args.image
    if not image_path.is_absolute():
        image_path = PROJECT_DIR / image_path

    image = cv2.imread(str(image_path))
    if image is None:
        parser.error(f"Could not load image: {image_path}")

    height, width, channels = image.shape
    print(f"Image loaded: {image_path}")
    print(f"Width: {width}, height: {height}, channels: {channels}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    detector = OwlV2Detector(threshold=args.threshold)
    detections = detector.detect(pil_image)
    if not detections:
        parser.error(
            f"No candidates met threshold {args.threshold:.2f}; "
            "no bandage was applied."
        )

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
    detections_path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(detections_path)
    print(f"Detection preview saved to: {detections_path}")

    preview_bgr = cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2BGR)
    try:
        cv2.imshow("Review detections, then choose a candidate in the terminal", preview_bgr)
        cv2.waitKey(0)
    finally:
        cv2.destroyAllWindows()

    while True:
        choice = input(
            f"Choose candidate number(s) (1-{len(detections)}), m to draw "
            "wound box(es), or q to cancel: "
        ).strip()
        if choice.lower() == "q":
            print("Bandage placement cancelled.")
            return

        if choice.lower() == "m":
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
            break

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
        selected_detections = [detections[index - 1] for index in candidate_indices]
        selected_boxes = [detection.box for detection in selected_detections]
        selection_labels = [
            f"Candidate {index}: {detection.prompt} ({detection.score:.3f})"
            for index, detection in zip(candidate_indices, selected_detections)
        ]
        break

    result = image.copy()
    for box in selected_boxes:
        result = apply_bandage(result, box)

    output_path = args.output
    if output_path is None:
        output_path = PROJECT_DIR / "data" / "output" / f"{image_path.stem}_bandaged.png"
    elif not output_path.is_absolute():
        output_path = PROJECT_DIR / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), result):
        parser.error(f"Could not save result to: {output_path}")

    for label in selection_labels:
        print(f"Applied bandage to {label}.")
    print(f"Bandaged image saved to: {output_path}")
    cv2.imshow("Bandage result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()