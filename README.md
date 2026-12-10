# FlocCare Wound Detection

A learning project for exploring computer vision in Python. The assignment goal is to detect a visible wound on an arm in a photo and place a digital bandage over it.

> **Project status:** The default CLI automatically overlays up to two OWLv2 candidates. OWLv2 is a general prompt-based detector, so its scores and boxes are not reliable wound annotations; the automatic filters reduce duplicates and oversized boxes but do not establish detection accuracy. Elongated high-contrast marks get a locally refined box and estimated angle. The bandage is tinted toward nearby skin and composited with softened edges, a shallow curve, and a subtle shadow. Use `--review` to inspect candidates or draw boxes manually.
>
> This is a visual demo project, not a medical tool. Any result must be reviewed by a person and must not be used to diagnose or treat an injury.

## What the finished demo should do

1. Load an arm photo and check that it was read correctly.
2. Run a suitable wound detector.
3. Use the detected wound location to size, rotate, and position a bandage overlay.
4. Save the original and treated images, plus a before-and-after comparison.
5. Test at least two permitted-to-use arm images and document successes and limitations.

## Tools

- **Python** — application code and project pipeline.
- **OpenCV** — image loading and computer-vision operations. OpenCV reads color images in **BGR** channel order by default.
- **NumPy** — represents and manipulates image pixels as arrays. An image array commonly has shape `(height, width, channels)`.
- **Pillow** — RGB conversion and drawing detection previews; OpenCV and NumPy
  blend the transparent bandage PNG.
- **OWLv2** — a general prompt-based detector used to generate wound candidates. It may return broad or incorrect boxes, so confidence scores are not proof of wound localization.

The first run downloads OWLv2 model files. This is a visual demo, not a medical tool; do not use it to diagnose or treat an injury.

## Setup

From the project directory, create and activate a virtual environment:

```zsh
python3 -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```zsh
python -m pip install -r requirements.txt
```

Run the demo from the project directory. It automatically applies up to two
high-scoring, non-overlapping detections that pass the box-area sanity check;
the default confidence threshold is `0.25`.

```zsh
python main.py --image data/input/wound1.png
```

Without `--output`, this saves to
`data/output/wound1_bandaged.png` (the input filename stem plus
`_bandaged.png`). The detection preview is saved to
`data/detections/wound1_detections.png`. Use `--output` to choose another
result filename. Each successful run also saves an original copy to
`data/output/<image-stem>_original.png` and a labeled before-and-after image to
`data/comparisons/<image-stem>_comparison.png`.

For interactive candidate review or manual boxes, pass `--review`. The review
window supports up to two boxes and works even when OWLv2 finds no candidates:

```zsh
python main.py --image data/input/wound2.png --review
```

In the manual window, click-drag and release to add a box; use `u` to undo the
last box and Esc to finish. Automatic mode requires no graphical desktop; it
saves the detection preview and bandaged image under `data/detections/` and
`data/output/`.

## Web interface

Run the local HTML upload interface from the project directory:

```zsh
python web_app.py
```

Open `http://127.0.0.1:8000`, choose an arm image, and select **Detect and
preview**. The page shows the original and bandaged result side by side and lets
you download the result. The first upload may take longer while OWLv2 loads.
Uploaded images are processed in memory and are not saved by the web app. The
server accepts PNG, JPG, and WebP images up to 10 MB and binds to localhost by
default. It uses the same automatic detection pipeline as the CLI; manual
candidate review remains available from `main.py --review`.

## Project layout

```text
.
├── main.py             # Command-line entry point and user selection
├── web_app.py          # Local upload interface server
├── web/
│   └── index.html      # Responsive HTML/CSS/JavaScript frontend
├── src/
│   ├── detector.py     # OWLv2 candidate detection
│   ├── image_utils.py  # Image loading, conversion, and saving
│   ├── bandage.py      # Bandage transformation and compositing
│   ├── placement.py    # Local wound refinement and angle estimation
│   └── pipeline.py     # Detection and bandage orchestration
├── data/
│   ├── input/          # Sample arm photos
│   └── examples/       # Before/after images and demo walkthrough
├── assets/
│   └── bandage_overlay.png  # Transparent bandage artwork
├── tests/              # Focused pipeline tests
└── requirements.txt    # Python dependencies
```

OWLv2 returns axis-aligned boxes. When local color and brightness contrast
identify an elongated mark, the overlay uses a tighter box and an angle
estimated with PCA. Other candidates keep horizontal or vertical box-based
orientation. A shallow warp adds curve and taper, but the demo does not infer
the arm's full 3D shape or camera perspective.

See [APPROACH.md](APPROACH.md) for the method and [TEST_REPORT.md](TEST_REPORT.md) for measured results and limitations.

## Example results

The examples use the two supplied arm images. Each comparison shows the input
beside the automatic OWLv2 result; see [TEST_REPORT.md](TEST_REPORT.md) for
placement errors and limitations.

![Before and after for wound1.png](data/examples/wound1_comparison.png)

![Before and after for wound2.png](data/examples/wound2_comparison.png)

[Watch the 27-second CLI walkthrough](data/examples/floccare_demo.mp4). It shows the
two CLI runs, relevant placement logic, and before/after results. It is a rendered
walkthrough rather than a live screen recording.

## Build it in learning steps

1. **Inspect an image:** load one with OpenCV, check for a failed read, print its shape, and understand `(height, width, channels)`.
2. **Learn coordinates:** crop a region using NumPy slicing (`image[y1:y2, x1:x2]`). Remember that array indexing is `[y, x]`.
3. **Choose and test a detector:** confirm it can return a wound bounding box and confidence score. Detection boxes often use `(x1, y1, x2, y2)`, but check the chosen model's output.
4. **Place the bandage:** compute the box center, select a size with enough coverage, rotate if appropriate, and composite a transparent image.
5. **Save and evaluate:** save both versions and compare placement across different image conditions. Record false detections and missed wounds, not only successful cases.

## Model selection notes

Do not assume a general-purpose YOLO model recognizes wounds: check its class labels and training data. Search model repositories and linked research for wound-specific detectors. A text-prompt/zero-shot detector can be an alternative to investigate, but its results on wounds still need testing. Verify the model and dataset license before using them. Training a model from scratch is not required if a suitable pretrained model is available.

## Assignment deliverables

- At least two before-and-after image examples using permitted images.
- A test report describing image variations, outcomes, and limitations.
- A 150–300-word approach note explaining the model, libraries, method, and assumptions.
- A short project walkthrough video showing CLI output and before-and-after results.

Avoid publishing private photos without permission. This project is for demonstrating image processing and model integration, not for clinical use.
