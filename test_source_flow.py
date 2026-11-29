import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from source_flow import image_motion


class PixelMotionTests(unittest.TestCase):
    def test_patch_track_is_independent_of_annotated_jump_and_cuts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slide.avi"
            width, height = 128, 96
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (width, height)
            )
            self.assertTrue(writer.isOpened())
            texture = np.random.default_rng(6).integers(
                0, 256, (height, width), np.uint8
            )
            for i in range(5):
                img = np.roll(texture, 2 * i, axis=1)
                writer.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
            writer.release()
            marked = np.array(
                [[[[48 + 2 * i, 48]]] for i in range(5)], dtype=np.float32
            )
            marked[2, 0, 0, 0] += 24
            data = dict(
                status=np.ones((5, 1, 1)),
                observed_px=marked,
                landmark_origin=np.ones((5, 1, 1)),
                cuts=np.array([0, 3]),
            )
            flow = image_motion(path, data)
            self.assertTrue(np.isnan(flow[[0, 3]]).all())
            np.testing.assert_allclose(flow[[1, 2, 4], 0, 0], [[2, 0]] * 3, atol=0.3)
