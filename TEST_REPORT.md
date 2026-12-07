# Test report

## Environment and method

- Python 3.9.6, OpenCV, NumPy, Pillow, PyTorch, and Transformers from `requirements.txt`.
- OWLv2 prompts and threshold were held constant at `0.30` for the two-image comparison.
- Detection boxes use `(left, top, right, bottom)` pixel coordinates.

## Image cases

| Image | Size | Observed result |
|---|---:|---|
| `wound1.png` | 650 × 433 | Two candidates at `0.30`: score `0.425`, box `(236, 289, 271, 333)`, near the elbow lesion; score `0.327`, box `(297, 87, 404, 289)`, much broader than the forearm abrasion. The second box is rejected for automatic overlay sizing because its 202 px long side exceeds the 35% image-size guard. |
| `wound2.png` | 236 × 185 | No candidates at `0.30`. At `0.10`, seven candidates appeared. The two highest boxes, `(134, 35, 162, 146)` at `0.294` and `(21, 34, 49, 155)` at `0.268`, align with the two visible linear marks. Other candidates include broad false positives, including a near-full-image box `(1, 5, 235, 185)` at `0.246`. Lowering the threshold surfaced plausible boxes but also clutter and false positives. |

## Code checks

- Four focused unit tests pass: broad automatic boxes are rejected, manual regions can still be overlaid, manual placement rejects more than two boxes, and the custom selector preserves up to two click-dragged boxes.
- Manual placement is limited to two boxes so accidental extra ROI confirmations cannot create many overlays.
- Python compilation and `main.py --help` pass.
- Manual box dimensions choose horizontal or vertical bandage orientation. Arbitrary wound-angle estimation is not implemented.

## Limitations and remaining visual check

OWLv2 did not find either visible mark in `wound2.png` at the default threshold. Its lower-threshold candidates include broad errors, so model confidence alone is not sufficient. The mouse-driven manual selection and final appearance should still be reviewed interactively on the target machine. No diagnostic or treatment use is intended.
