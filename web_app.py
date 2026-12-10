from __future__ import annotations

import argparse
import base64
import json
import threading
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import cv2
import numpy as np

from src.detector import OwlV2Detector
from src.image_utils import to_pil_rgb
from src.pipeline import create_bandaged_image, select_automatic_detections
from src.placement import estimate_wound_placement


PROJECT_DIR = Path(__file__).resolve().parent
HTML_PATH = PROJECT_DIR / "web" / "index.html"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

_detector: OwlV2Detector | None = None
_detector_lock = threading.Lock()
_inference_lock = threading.Lock()


def get_detector() -> OwlV2Detector:
    """Load OWLv2 once and reuse it for later uploads."""
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = OwlV2Detector(threshold=0.25)
    return _detector


def image_data_url(image: np.ndarray) -> str:
    success, encoded = cv2.imencode(
        ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92]
    )
    if not success:
        raise ValueError("Could not encode the processed image.")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def process_image(image_bytes: bytes) -> dict[str, Any]:
    """Run automatic detection and return browser-ready before/after images."""
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("This file could not be read as an image.")

    height, width = image.shape[:2]
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError("This image is too large. Please use an image under 24 megapixels.")

    detector = get_detector()
    with _inference_lock:
        detections = detector.detect(to_pil_rgb(image))

    selected = select_automatic_detections(detections, image.shape)
    placements = [
        estimate_wound_placement(image, detection.box) for detection in selected
    ]
    result = create_bandaged_image(image, placements) if placements else image.copy()

    details = []
    for detection, placement in zip(selected, placements):
        angle = (
            f"{placement.angle_degrees:.1f}°"
            if placement.angle_degrees is not None
            else "box-aligned"
        )
        details.append(
            {
                "prompt": detection.prompt,
                "score": round(float(detection.score), 3),
                "angle": angle,
            }
        )

    message = (
        f"Applied {len(selected)} bandage{'s' if len(selected) != 1 else ''}."
        if selected
        else "No suitable wound candidates were found at the current threshold."
    )
    return {
        "width": width,
        "height": height,
        "message": message,
        "detections": details,
        "before": image_data_url(image),
        "after": image_data_url(result),
    }


class FlocCareHandler(BaseHTTPRequestHandler):
    server_version = "FlocCareDemo/1.0"

    def do_GET(self) -> None:
        if urlsplit(self.path).path != "/":
            self.send_error(404, "Page not found")
            return
        try:
            html = HTML_PATH.read_bytes()
        except OSError:
            self.send_error(500, "The web interface file is missing")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(html)

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/process":
            self.send_json(404, {"error": "Endpoint not found."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid upload request."})
            return
        if content_length <= 0:
            self.send_json(400, {"error": "Choose an image to upload."})
            return
        if content_length > MAX_UPLOAD_BYTES:
            self.send_json(413, {"error": "Please upload an image smaller than 10 MB."})
            return

        content_type = self.headers.get("Content-Type", "")
        if not content_type.lower().startswith("multipart/form-data;"):
            self.send_json(400, {"error": "Upload the image using the form."})
            return

        body = self.rfile.read(content_length)
        if len(body) != content_length:
            self.send_json(400, {"error": "The upload was incomplete. Please try again."})
            return

        try:
            upload_name, image_bytes = self.parse_upload(content_type, body)
            if Path(upload_name).suffix.lower() not in ALLOWED_SUFFIXES:
                raise ValueError("Choose a PNG, JPG, or WebP image.")
            result = process_image(image_bytes)
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
            return
        except Exception as error:  # keep server errors out of the browser response
            print(f"FlocCare processing error: {error}")
            self.send_json(
                500,
                {"error": "Processing failed. Check the server terminal for details."},
            )
            return

        self.send_json(200, result)

    @staticmethod
    def parse_upload(content_type: str, body: bytes) -> tuple[str, bytes]:
        headers = (
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode(
                "latin-1"
            )
        )
        message = BytesParser(policy=default).parsebytes(headers + body)
        if not message.is_multipart():
            raise ValueError("The upload form was not valid.")
        for part in message.iter_parts():
            if part.get_param("name", header="content-disposition") != "image":
                continue
            payload = part.get_payload(decode=True)
            filename = part.get_filename()
            if not payload or not filename:
                raise ValueError("Choose an image to upload.")
            return filename, payload
        raise ValueError("Choose an image to upload.")

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format_string: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {format_string % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FlocCare local web demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), FlocCareHandler)
    print(f"FlocCare web demo running at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping FlocCare web demo.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
