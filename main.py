from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.detector import draw_detections
from src.image_utils import (
    BGRImage,
    load_bgr_image,
    make_before_after_comparison,
    resolve_project_path,
    save_bgr_image,
    save_pil_image,
    to_bgr_image,
)
from src.pipeline import (
    MAX_MANUAL_BOXES,
    create_bandaged_image,
    detect_wounds,
    select_automatic_detections,
)
from src.placement import estimate_wound_placement

PROJECT_DIR = Path(__file__).resolve().parent


def select_manual_boxes(image: BGRImage) -> list[tuple[int, int, int, int]]:
    """Collect up to two persistent click-and-drag wound boxes."""
    boxes: list[tuple[int, int, int, int]] = []
    start: tuple[int, int] | None = None
    cursor: tuple[int, int] | None = None
    window_name = "Draw up to 2 wound boxes"

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        nonlocal start, cursor
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN and len(boxes) < MAX_MANUAL_BOXES:
            start = (x, y)
            cursor = start
        elif event == cv2.EVENT_MOUSEMOVE and start is not None:
            cursor = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and start is not None:
            left, right = sorted((start[0], x))
            top, bottom = sorted((start[1], y))
            if left < right and top < bottom:
                boxes.append((left, top, right, bottom))
            start = None
            cursor = None

    print(
        "Click-drag and release to add each box. Esc finishes; "
        "u removes the last box."
    )
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)
    try:
        while True:
            preview = image.copy()
            for index, (left, top, right, bottom) in enumerate(boxes, start=1):
                cv2.rectangle(preview, (left, top), (right, bottom), (255, 0, 0), 2)
                cv2.putText(
                    preview,
                    str(index),
                    (left, max(14, top - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    1,
                )
            if start is not None and cursor is not None:
                cv2.rectangle(preview, start, cursor, (0, 255, 0), 2)
            cv2.imshow(window_name, preview)
            key = cv2.waitKey(20) & 0xFF
            if key == 27:
                break
            if key in (ord("u"), ord("U")) and boxes:
                boxes.pop()
    finally:
        cv2.destroyWindow(window_name)
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automatically detect wound candidates and place bandages."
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
        default=0.25,
        help="Minimum OWLv2 score for automatic selection (0 to 1).",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Interactively review candidates or draw manual wound boxes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path (default: data/output/<image-stem>_bandaged.png).",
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
        if args.review:
            print(
                f"\nNo candidates met threshold {args.threshold:.2f}. "
                "You can still draw wound boxes manually."
            )
        else:
            print(
                f"\nNo candidates met threshold {args.threshold:.2f}; "
                "no bandage was applied. Try --review to draw boxes manually."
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

    if args.review:
        preview_bgr = to_bgr_image(preview)
        try:
            cv2.imshow("Review detections, then choose in the terminal", preview_bgr)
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
                prompt = "No candidates available; enter m to draw boxes or q to cancel: "
            choice = input(prompt).strip()
            if choice.lower() == "q":
                print("Bandage placement cancelled.")
                return

            manual_selection = False
            if choice.lower() == "m":
                manual_selection = True
                selected_boxes = select_manual_boxes(image)
                if not selected_boxes:
                    print("No wound boxes selected; bandage placement cancelled.")
                    return
                selection_labels = [
                    f"Manual wound box {index}"
                    for index in range(1, len(selected_boxes) + 1)
                ]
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
                    index < 1 or index > len(detections)
                    for index in candidate_indices
                ):
                    print(f"Choose candidate numbers from 1 to {len(detections)}.")
                    continue
                candidate_indices = list(dict.fromkeys(candidate_indices))
                selected_detections = [
                    detections[index - 1] for index in candidate_indices
                ]
                selected_boxes = [detection.box for detection in selected_detections]
                selected_boxes = [
                    estimate_wound_placement(image, box) for box in selected_boxes
                ]
                selection_labels = [
                    f"Candidate {index}: {detection.prompt} ({detection.score:.3f})"
                    for index, detection in zip(
                        candidate_indices, selected_detections
                    )
                ]

            try:
                result = create_bandaged_image(
                    image,
                    selected_boxes,
                    manual=manual_selection,
                )
            except ValueError as error:
                print(error)
                continue
            break
    else:
        selected_detections = select_automatic_detections(
            detections, image.shape
        )
        if not selected_detections:
            print(
                "No candidates passed automatic box filtering; "
                "no bandage was applied. Use --review to inspect manually."
            )
            return
        selected_boxes = [
            estimate_wound_placement(image, detection.box)
            for detection in selected_detections
        ]
        selection_labels = [
            f"Automatic candidate: {detection.prompt} ({detection.score:.3f})"
            for detection in selected_detections
        ]
        for label, placement in zip(selection_labels, selected_boxes):
            angle = (
                f"{placement.angle_degrees:.1f}°"
                if placement.angle_degrees is not None
                else "box-aligned"
            )
            print(
                f"{label}; refined box={placement.box}; angle={angle}; "
                f"length={placement.target_length:.0f}px"
            )
        result = create_bandaged_image(image, selected_boxes)

    output_path = args.output
    if output_path is None:
        output_path = PROJECT_DIR / "data" / "output" / f"{image_path.stem}_bandaged.png"
    elif not output_path.is_absolute():
        output_path = PROJECT_DIR / output_path
    original_path = (
        PROJECT_DIR / "data" / "output" / f"{image_path.stem}_original.png"
    )
    comparison_path = (
        PROJECT_DIR / "data" / "comparisons" / f"{image_path.stem}_comparison.png"
    )
    save_bgr_image(image, original_path)
    save_bgr_image(result, output_path)
    save_bgr_image(make_before_after_comparison(image, result), comparison_path)

    for label in selection_labels:
        print(f"Applied bandage to {label}.")
    print(f"Bandaged image saved to: {output_path}")
    print(f"Original image saved to: {original_path}")
    print(f"Before-and-after comparison saved to: {comparison_path}")
    if args.review:
        cv2.imshow("Bandage result", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
