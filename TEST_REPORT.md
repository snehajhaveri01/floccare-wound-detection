# Test report

## Environment and method

- Python 3.9.6, OpenCV, NumPy, Pillow, PyTorch, and Transformers from `requirements.txt`.
- OWLv2 was run at the automatic-mode default threshold of `0.25` on both images.
- Automatic mode chooses up to two highest-scoring non-overlapping boxes that cover no more than 15% of the image area. These are selection safeguards, not measures of wound accuracy.
- Detection boxes use `(left, top, right, bottom)` pixel coordinates.
- Elongated candidate boxes are refined with local color and brightness contrast; PCA estimates their direction when the detected pixels are sufficiently elongated.

## Image cases

| Image | Size | Observed result |
|---|---:|---|
| `wound1.png` | 650 × 433 | Two candidates at `0.25` were applied. The elbow candidate `(236, 289, 271, 333)` keeps box-based orientation and gets a 54 px overlay. The broad forearm candidate `(297, 87, 404, 289)` is refined to `(288, 135, 370, 300)`; PCA estimates `-65°` and a 153 px overlay, aligning with the diagonal abrasion. This is a color-contrast heuristic, not an annotated boundary. |
| `wound2.png` | 236 × 185 | Two candidates at `0.25` were applied: `(134, 35, 162, 146)` at `0.294` and `(21, 34, 49, 155)` at `0.268`. Local contrast did not yield reliable refinement, so both keep box-based vertical orientation with 111 px and 121 px overlays. They cover the linear marks with a small margin. At `0.10`, the near-full-image false positive `(1, 5, 235, 185)` at `0.246` remains excluded. |

## Code checks

- Fifteen focused unit tests pass with `.venv/bin/python -m unittest discover -s tests -v`.
  Coverage includes automatic top-two selection, duplicate suppression, full-image
  box rejection, box bounds and scale validation, manual overlay, the two-box limit,
  the mouse selector, comparison image layout and validation, and local skin-tone
  adaptation, diagonal angle estimation, and curved compositing.
- Manual placement is limited to two boxes so accidental extra ROI confirmations cannot create many overlays.
- The CLI ran on both images at threshold `0.25` using the locally cached OWLv2 model in offline mode. `main.py --help` and `git diff --check` pass.
- Each successful run saves the source image under `data/output/<image-stem>_original.png` and a labeled side-by-side comparison under `data/comparisons/<image-stem>_comparison.png`. The two comparison images and treated images are included under `data/examples/`.
- The `--review` candidate-selection flow was exercised on `wound1.png` with OWLv2 and output writes live and display calls stubbed. Selecting candidate 2 applied the refined diagonal angle and saved the result; live keyboard interaction with the Cocoa windows remains unverified in this session.
- `data/examples/floccare_demo.mp4` is a 27-second rendered CLI walkthrough. It shows both runs, relevant placement logic, and both before/after results: a diagonal abrasion and compact wound on a 650 × 433 image, then two lower-contrast vertical marks on a 236 × 185 image. The session had no active display, so this is not a live desktop screen recording; it also does not exercise the interactive `--review` window.
- Manually drawn boxes still use horizontal or vertical orientation. Angle estimation only runs when local image contrast produces a reliable elongated region.

## Visual review

Color adaptation, softened edges, and the shallow warp make the overlays sit closer to the surrounding skin. The wound2 bandages cover the two vertical marks with a small margin. The wound1 forearm bandage now follows the diagonal abrasion. The artwork remains stylized; the shallow curve and taper do not reproduce full arm perspective or curvature.

## Limitations and next evaluation

These two visual examples are not a detector evaluation: the repository has no ground-truth wound-box annotations or wound-specific checkpoint. OWLv2's scores are not probabilities of a wound, and the local color heuristic can miss low-contrast wounds or select unrelated red areas. A fair next step is to benchmark on a licensed, annotated holdout set using box metrics such as precision, recall, and mAP. The interactive `--review` window still needs testing on the target desktop. No diagnostic or treatment use is intended.
