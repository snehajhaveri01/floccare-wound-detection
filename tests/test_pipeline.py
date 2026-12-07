import unittest

import numpy as np

from src.pipeline import create_bandaged_image


class BandagePipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.zeros((433, 650, 3), dtype=np.uint8)

    def test_rejects_broad_automatic_detection_box(self) -> None:
        with self.assertRaisesRegex(ValueError, "draw a tight box"):
            create_bandaged_image(
                self.image,
                [(297, 87, 404, 289)],
            )

    def test_manual_box_can_cover_large_wound_region(self) -> None:
        result = create_bandaged_image(
            self.image,
            [(297, 87, 404, 289)],
            manual=True,
        )

        self.assertEqual(result.shape, self.image.shape)
        self.assertTrue(np.any(result != self.image))

    def test_manual_angle_supports_diagonal_rotation(self) -> None:
        box = (250, 150, 290, 190)
        horizontal = create_bandaged_image(
            self.image,
            [box],
            manual=True,
            angles=[0],
        )
        diagonal = create_bandaged_image(
            self.image,
            [box],
            manual=True,
            angles=[35],
        )

        self.assertEqual(diagonal.shape, self.image.shape)
        self.assertFalse(np.array_equal(horizontal, diagonal))


if __name__ == "__main__":
    unittest.main()
