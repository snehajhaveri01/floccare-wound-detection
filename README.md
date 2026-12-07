# FlocCare Wound Detection

A learning project for exploring computer vision in Python. The assignment goal is to detect a visible wound on an arm in a photo and place a digital bandage over it.

> **Project status:** This repository is in the learning/setup stage. The files under `src/` currently contain planning notes; image detection and bandage placement are not implemented yet.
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
- **Pillow** — convenient image operations and transparent PNG compositing.
- **Detection model (to be selected)** — must locate a wound, not just classify an image. Check its labels, training data, license, output format, and performance on suitable examples before choosing it.

The current Python environment has OpenCV, NumPy, and Pillow installed. A detector framework/model will be added after a suitable model has been researched and selected.

## Setup

From the project directory, create and activate a virtual environment:

```zsh
python3 -m venv .venv
source .venv/bin/activate
```

Install the image libraries:

```zsh
python -m pip install opencv-python numpy pillow
```

Using `python -m pip` runs pip with the active Python interpreter. When the project dependencies are finalized, add them to `requirements.txt` so the setup can be reproduced with:

```zsh
python -m pip install -r requirements.txt
```

## Project layout

```text
.
├── main.py             # Planned command-line entry point
├── src/
│   ├── detector.py     # Planned wound-detection logic
│   ├── image-utils.py  # Planned image loading and helper operations
│   ├── bandage.py      # Planned bandage transformation/compositing
│   └── pipeline.py     # Planned end-to-end flow
├── models/             # Intended location for model files or model notes
├── data/               # Intended location for permitted test images
├── assets/             # Intended location for bandage artwork
├── tests/              # Planned automated tests
└── requirements.txt    # Python dependencies
```

These are planned responsibilities; the implementation is not complete yet.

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
- A short screen recording showing the program running and the before-and-after results.

Avoid publishing private photos without permission. This project is for demonstrating image processing and model integration, not for clinical use.