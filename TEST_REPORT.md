# Test report

## Environment and method

- Python 3.9.6, OpenCV, NumPy, Pillow, PyTorch, and Transformers from `requirements.txt`.
- OWLv2 was run at the automatic-mode default threshold of `0.25` on both images.
- Automatic mode chooses up to two highest-scoring non-overlapping boxes that cover no more than 15% of the image area. These are selection safeguards, not measures of wound accuracy.
- Detection boxes use `(left, top, right, bottom)` pixel coordinates.

## Image cases

| Image | Size | Observed result |
|---|---:|---|
| `wound1.png` | 650 × 433 | Two candidates at `0.25` were applied: score `0.425`, box `(236, 289, 271, 333)`, near the elbow lesion; score `0.327`, box `(297, 87, 404, 289)`, covering the forearm abrasion. The latter is a large box relative to the lesion and produces a long overlay; its correctness has not been measured against an annotation. |
| `wound2.png` | 236 × 185 | Two candidates at `0.25` were applied: `(134, 35, 162, 146)` at `0.294` and `(21, 34, 49, 155)` at `0.268`. They visually align with the two linear marks. At `0.10`, additional low-scoring boxes include the near-full-image false positive `(1, 5, 235, 185)` at `0.246`, which both the default threshold and area filter exclude. |

## Code checks

- Seven focused unit tests pass, covering automatic top-two selection, duplicate suppression, full-image box rejection, box bounds and scale validation, manual overlay, the two-box limit, and the mouse selector.
- Manual placement is limited to two boxes so accidental extra ROI confirmations cannot create many overlays.
- The CLI ran unattended on both images with explicit `--output` paths `data/output/wound1_auto.png` and `data/output/wound2_auto.png`. Without `--output`, it saves to `data/output/<image-stem>_bandaged.png`. `main.py --help` and `git diff --check` pass.
- Manual box dimensions choose horizontal or vertical bandage orientation. Arbitrary wound-angle estimation is not implemented.

## Visual review

Both before/after pairs clearly show the original marks and overlay placement. The wound2 overlays are centered and aligned with the two vertical marks. The wound1 forearm overlay is notably long relative to the lesion. In both images, the bandage artwork looks flat and sticker-like, without perspective or skin-curvature effects. The results are clear for a demo, but not fully photorealistic or convincing as a natural placement.

## Limitations and next evaluation

These two visual examples are not a detector evaluation: the repository has no ground-truth wound-box annotations or wound-specific checkpoint. OWLv2's scores are not probabilities of a wound, and non-maximum suppression only reduces duplicate boxes; neither validates localization. A fair next step is to benchmark OWLv2 against a wound-specific model on a licensed, annotated holdout set using box metrics such as precision, recall, and mAP. The interactive `--review` window still needs testing on the target desktop. No diagnostic or treatment use is intended.
