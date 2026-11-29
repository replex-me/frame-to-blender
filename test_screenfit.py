import unittest

import numpy as np

import anatomy as A
from screenfit import project, refine_pixels


class ScreenFitTests(unittest.TestCase):
    def test_traced_wrist_moves_toward_image_and_stops_at_cut(self):
        count = 16
        xyz = np.broadcast_to(A.REST + [0, 4, 1], (count, 1, len(A.NAMES), 3)).copy()
        data = {
            "xyz": xyz,
            "status": np.zeros(xyz.shape[:-1], np.uint8),
            "fps": 24.0,
            "cuts": np.array([0, 8]),
            "camera_origin": np.zeros((count, 3)),
            "camera_axes": np.broadcast_to(np.eye(3), (count, 3, 3)),
            "size": np.array([640, 360]),
            "focal": np.ones(count),
        }
        pixel = project(data, xyz)[0][7, 0, 13] + [-7, -14]
        pages = [{"actors": {"0": {}}} for _ in xyz]
        pages[7]["actors"]["0"]["13"] = [*pixel, "visible"]
        projected = refine_pixels(data, pages)["projected_px"]
        self.assertLess(np.linalg.norm(projected[7, 0, 13] - pixel), 6)
        np.testing.assert_allclose(
            projected[8:, 0, 13], project(data, xyz)[0][8:, 0, 13], atol=0.03
        )
        pages[7]["interpolated"] = True
        no_anchor = refine_pixels(data, pages)["projected_px"]
        np.testing.assert_allclose(
            no_anchor[:, 0, 13], project(data, xyz)[0][:, 0, 13], atol=0.03
        )
