import unittest
from typing import Callable
from unittest.mock import patch

import cv2
import numpy as np

from main import select_manual_boxes
from src.bandage import (
    _adapt_bandage_color,
    _curve_and_taper_bandage,
    _estimate_skin_color,
    apply_bandage,
)
from src.detector import Detection
from src.image_utils import make_before_after_comparison
from src.pipeline import create_bandaged_image, select_automatic_detections
from src.placement import estimate_wound_placement


class BandagePipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.zeros((433, 650, 3), dtype=np.uint8)

    def test_rejects_full_image_box(self) -> None:
        with self.assertRaisesRegex(ValueError, "covers too much"):
            create_bandaged_image(
                self.image,
                [(0, 0, 650, 433)],
            )

    def test_before_after_comparison_labels_matching_panels(self) -> None:
        before = np.zeros((8, 10, 3), dtype=np.uint8)
        after = np.full((8, 10, 3), 255, dtype=np.uint8)

        comparison = make_before_after_comparison(before, after)

        self.assertEqual(comparison.shape, (40, 22, 3))
        np.testing.assert_array_equal(comparison[32:, :10], before)
        np.testing.assert_array_equal(comparison[32:, 12:], after)

    def test_before_after_comparison_rejects_different_dimensions(self) -> None:
        before = np.zeros((8, 10, 3), dtype=np.uint8)
        after = np.zeros((10, 8, 3), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "matching dimensions"):
            make_before_after_comparison(before, after)

    def test_skin_color_estimate_samples_outside_wound_box(self) -> None:
        skin = np.array([80, 120, 160], dtype=np.uint8)
        image = np.full((30, 30, 3), skin, dtype=np.uint8)
        image[10:20, 10:20] = (0, 0, 255)

        estimate = _estimate_skin_color(image, (10, 10, 20, 20))

        np.testing.assert_array_equal(estimate, skin)

    def test_bandage_color_moves_toward_local_skin_tone(self) -> None:
        bandage = np.full((4, 4, 4), 255, dtype=np.uint8)
        bandage[:, :, :3] = (90, 160, 220)
        skin = np.array([150, 175, 205], dtype=np.uint8)
        before_lab = cv2.cvtColor(
            bandage[:, :, :3], cv2.COLOR_BGR2LAB
        ).astype(np.float32)
        target_lab = cv2.cvtColor(
            skin.reshape(1, 1, 3), cv2.COLOR_BGR2LAB
        ).astype(np.float32)[0, 0]

        adapted = _adapt_bandage_color(bandage, skin)
        after_lab = cv2.cvtColor(
            adapted[:, :, :3], cv2.COLOR_BGR2LAB
        ).astype(np.float32)

        self.assertLess(
            np.linalg.norm(after_lab.mean(axis=(0, 1)) - target_lab),
            np.linalg.norm(before_lab.mean(axis=(0, 1)) - target_lab),
        )

    def test_long_diagonal_mark_gets_refined_box_and_angle(self) -> None:
        image = np.full((140, 160, 3), (140, 170, 205), dtype=np.uint8)
        cv2.line(image, (45, 95), (115, 45), (35, 50, 150), 9)

        placement = estimate_wound_placement(image, (25, 25, 135, 115))

        self.assertIsNotNone(placement.angle_degrees)
        self.assertAlmostEqual(placement.angle_degrees, -35.5, delta=12)
        self.assertLess(
            (placement.box[2] - placement.box[0])
            * (placement.box[3] - placement.box[1]),
            110 * 90,
        )

    def test_compact_candidate_gets_coverage_margin(self) -> None:
        image = np.full((80, 80, 3), (140, 170, 205), dtype=np.uint8)

        placement = estimate_wound_placement(image, (20, 20, 40, 35))

        self.assertIsNone(placement.angle_degrees)
        self.assertGreater(placement.target_length, 20)

    def test_curve_adds_transparent_padding_without_changing_length(self) -> None:
        bandage = np.full((20, 80, 4), (120, 170, 220, 255), dtype=np.uint8)

        curved = _curve_and_taper_bandage(bandage)

        self.assertEqual(curved.shape[1], bandage.shape[1])
        self.assertGreater(curved.shape[0], bandage.shape[0])
        self.assertEqual(curved.shape[2], 4)

    def test_apply_bandage_follows_requested_diagonal_angle(self) -> None:
        image = np.full((160, 160, 3), (100, 150, 200), dtype=np.uint8)

        result = apply_bandage(
            image,
            (60, 70, 100, 90),
            angle_degrees=-35,
            target_length=90,
        )

        y_coords, x_coords = np.where(np.any(result != image, axis=2))
        points = np.column_stack((x_coords, y_coords)).astype(np.float32)
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov(points, rowvar=False))
        direction = eigenvectors[:, int(np.argmax(eigenvalues))]
        angle = (np.degrees(np.arctan2(direction[1], direction[0])) + 90) % 180 - 90
        self.assertAlmostEqual(angle, -35, delta=5)

    def test_automatic_selection_keeps_top_two_and_drops_full_frame(self) -> None:
        detections = [
            Detection((134, 35, 162, 146), 0.294, "injury"),
            Detection((21, 34, 49, 155), 0.268, "injury"),
            Detection((1, 5, 235, 185), 0.246, "injury"),
            Detection((157, 39, 229, 87), 0.109, "injury"),
        ]

        selected = select_automatic_detections(
            detections,
            (185, 236, 3),
        )

        self.assertEqual(selected, detections[:2])

    def test_automatic_selection_suppresses_duplicate_boxes(self) -> None:
        detections = [
            Detection((20, 20, 80, 80), 0.8, "wound"),
            Detection((25, 25, 85, 85), 0.7, "cut"),
            Detection((140, 50, 180, 90), 0.6, "injury"),
        ]

        selected = select_automatic_detections(detections, self.image.shape)

        self.assertEqual(selected, [detections[0], detections[2]])

    def test_manual_box_can_cover_large_wound_region(self) -> None:
        result = create_bandaged_image(
            self.image,
            [(297, 87, 404, 289)],
            manual=True,
        )

        self.assertEqual(result.shape, self.image.shape)
        self.assertTrue(np.any(result != self.image))

    def test_box_bounds_and_scale_are_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside image bounds"):
            create_bandaged_image(
                self.image,
                [(-1, 10, 20, 30)],
                manual=True,
            )
        with self.assertRaisesRegex(ValueError, "finite and greater than zero"):
            create_bandaged_image(
                self.image,
                [(20, 20, 40, 40)],
                manual=True,
                length_scale=float("nan"),
            )

    def test_manual_placement_rejects_more_than_two_boxes(self) -> None:
        boxes = [(250, 150, 290, 190)] * 3

        with self.assertRaisesRegex(ValueError, "at most 2 boxes"):
            create_bandaged_image(self.image, boxes, manual=True)

    def test_manual_selector_keeps_two_dragged_boxes_visible_until_finished(self) -> None:
        callbacks: list[Callable[[int, int, int, int, object], None]] = []
        wait_count = 0

        def capture_callback(
            window: str,
            callback: Callable[[int, int, int, int, object], None],
        ) -> None:
            self.assertEqual(window, "Draw up to 2 wound boxes")
            callbacks.append(callback)

        def simulate_input(delay: int) -> int:
            nonlocal wait_count
            self.assertEqual(delay, 20)
            callback = callbacks[0]
            if wait_count == 0:
                callback(cv2.EVENT_LBUTTONDOWN, 10, 20, 0, None)
                callback(cv2.EVENT_MOUSEMOVE, 30, 40, 0, None)
                callback(cv2.EVENT_LBUTTONUP, 30, 40, 0, None)
                wait_count += 1
                return -1
            if wait_count == 1:
                callback(cv2.EVENT_LBUTTONDOWN, 50, 60, 0, None)
                callback(cv2.EVENT_MOUSEMOVE, 70, 80, 0, None)
                callback(cv2.EVENT_LBUTTONUP, 70, 80, 0, None)
                wait_count += 1
                return -1
            return 27

        with (
            patch("main.cv2.namedWindow"),
            patch("main.cv2.setMouseCallback", side_effect=capture_callback),
            patch("main.cv2.imshow"),
            patch("main.cv2.waitKey", side_effect=simulate_input),
            patch("main.cv2.destroyWindow") as destroy_window,
        ):
            boxes = select_manual_boxes(self.image)

        self.assertEqual(boxes, [(10, 20, 30, 40), (50, 60, 70, 80)])
        destroy_window.assert_called_once()


if __name__ == "__main__":
    unittest.main()
