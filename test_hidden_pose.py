import unittest
import numpy as np
import anatomy
from direct_frame_pose import PARAMETERS, articulate, pose_objective


class HiddenPoseTests(unittest.TestCase):
    def test_fully_hidden_artist_remains_in_scene(self):
        pose = anatomy.REST + [0, 4, 1]
        marks = np.full((len(pose), 2), np.nan)
        status = np.zeros(len(pose), dtype=np.uint8)
        objective, _ = pose_objective(
            pose,
            np.eye(3),
            np.zeros(3),
            1,
            np.array([1920, 1080]),
            marks,
            status,
            previous=pose,
        )
        params = np.zeros((1, PARAMETERS))
        self.assertTrue(np.isfinite(objective(params, articulate(pose, params))).all())
        self.assertFalse(status.any())
