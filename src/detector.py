from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw


DEFAULT_PROMPTS = (
    "an open wound on human skin",
    "a cut on an arm",
    "an injury on skin",
)


@dataclass(frozen=True)
class Detection:
    """A wound candidate box in (left, top, right, bottom) pixel coordinates."""

    box: tuple[int, int, int, int]
    score: float
    prompt: str


class OwlV2Detector:
    """Find wound-like regions using OWLv2 text-conditioned object detection."""

    def __init__(
        self,
        prompts: Sequence[str] = DEFAULT_PROMPTS,
        threshold: float = 0.1,
        model_name: str = "google/owlv2-base-patch16-ensemble",
    ) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if not prompts:
            raise ValueError("at least one text prompt is required")

        try:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
        except ImportError as exc:
            raise RuntimeError(
                "OWLv2 needs PyTorch and Transformers. Install them before running detection."
            ) from exc

        self.torch: Any = torch
        self.prompts = tuple(prompts)
        self.threshold = threshold
        self.processor = Owlv2Processor.from_pretrained(model_name)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_name)
        self.model.eval()

    def detect(self, image: Image.Image) -> list[Detection]:
        """Return all prompt-matched boxes above the confidence threshold."""
        image = image.convert("RGB")
        width, height = image.size
        inputs = self.processor(
            text=[list(self.prompts)],
            images=image,
            return_tensors="pt",
        )

        with self.torch.inference_mode():
            outputs = self.model(**inputs)

        results = self.processor.post_process_object_detection(
            outputs=outputs,
            target_sizes=self.torch.tensor([(height, width)]),
            threshold=self.threshold,
        )[0]

        detections = []
        for box, score, label_id in zip(
            results["boxes"], results["scores"], results["labels"]
        ):
            left, top, right, bottom = (
                int(round(value)) for value in box.tolist()
            )
            left = max(0, min(left, width))
            right = max(0, min(right, width))
            top = max(0, min(top, height))
            bottom = max(0, min(bottom, height))
            if right <= left or bottom <= top:
                continue

            detections.append(
                Detection(
                    box=(left, top, right, bottom),
                    score=float(score),
                    prompt=self.prompts[int(label_id)],
                )
            )

        return sorted(detections, key=lambda detection: detection.score, reverse=True)


def draw_detections(
    image: Image.Image, detections: Sequence[Detection]
) -> Image.Image:
    """Draw labeled detections on a copy of the input image."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)

    for detection in detections:
        left, top, right, bottom = detection.box
        label = f"{detection.prompt} ({detection.score:.2f})"
        draw.rectangle(detection.box, outline="red", width=3)
        draw.text(
            (left, max(0, top - 16)),
            label,
            fill="red",
            stroke_width=2,
            stroke_fill="white",
        )

    return annotated


def _intersection_over_union(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def _suppress_overlapping_detections(
    detections: Sequence[Detection], iou_threshold: float = 0.5
) -> list[Detection]:
    """Keep the highest-scoring box when predictions overlap too much."""
    kept = []
    for candidate in sorted(
        detections, key=lambda detection: detection.score, reverse=True
    ):
        overlaps_kept_box = any(
            _intersection_over_union(candidate.box, accepted.box) > iou_threshold
            for accepted in kept
        )
        if not overlaps_kept_box:
            kept.append(candidate)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run OWLv2 wound-prompt detection and save boxed results."
    )
    parser.add_argument("image", type=Path, help="Path to the test image.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/detections.png"),
        help="Where to save the image with predicted boxes.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Minimum prediction score from 0 to 1.",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help="Detection text; repeat this option to test multiple prompts.",
    )
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    with Image.open(args.image) as source:
        image = source.convert("RGB")

    detector = OwlV2Detector(
        prompts=args.prompts or DEFAULT_PROMPTS,
        threshold=args.threshold,
    )
    detections = detector.detect(image)
    visible_detections = _suppress_overlapping_detections(detections)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    draw_detections(image, visible_detections).save(args.output)

    if detections:
        for detection in detections:
            print(
                f"{detection.prompt}: score={detection.score:.3f}, "
                f"box={detection.box}"
            )
    else:
        print("No candidate boxes found above the threshold.")
    if len(visible_detections) < len(detections):
        print(
            f"Visualization shows {len(visible_detections)} boxes after "
            f"overlap filtering (from {len(detections)} candidates)."
        )
    print(f"Annotated image saved to: {args.output}")


if __name__ == "__main__":
    main()
