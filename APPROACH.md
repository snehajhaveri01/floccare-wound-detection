# Approach note

This demo uses OWLv2, a prompt-conditioned object detector from Hugging Face Transformers, to propose wound boxes. Its scores and boxes are treated as candidates, not medical judgments: the general-purpose model can miss wounds or return regions much larger than the wound. OpenCV loads BGR images, NumPy handles image arrays, and Pillow converts images for the detector and draws candidate previews.

After detection, a person chooses candidates or draws one or more tight rectangular regions with OpenCV. Broad automatic boxes are rejected because sizing a bandage from a whole-forearm box creates an oversized overlay. The transparent BGRA bandage is cropped to visible pixels, rotated to follow the selected region, resized relative to its longest side, and alpha-blended onto the photo. For manual regions, the user can enter a separate angle in degrees clockwise from horizontal; leaving it blank uses the current horizontal/vertical box-based angle.

The demo assumes the bandage artwork is transparent, the input is an ordinary three-channel color photo, and the selected box is centered on the wound. It does not infer a wound’s exact boundary, arm curvature, camera perspective, skin depth, or an angle automatically. Test images must be used with permission. Results are visual mockups only and must not be used to diagnose or treat an injury.
