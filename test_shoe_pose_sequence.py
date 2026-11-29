import unittest

import numpy as np

import anatomy
from shoe_pose_sequence import _pose, fit_shoe_pose_sequences


class ShoePoseSequenceTests(unittest.TestCase):
    def test_limb_and_shoe_keep_lengths(self):
        original = anatomy.REST.copy() + [0, 4, 0.91]
        chain = (4, 5, 6)
        foot = anatomy.FEET[0]
        changed = _pose(original, chain, foot, np.array([0.08, -0.03, 0.01]), 1.0)
        for first, second in [(4, 5), (5, 6), (31, 32), (32, 33), (32, 34)]:
            self.assertAlmostEqual(
                np.linalg.norm(original[first] - original[second]),
                np.linalg.norm(changed[first] - changed[second]),
                places=6,
            )
        np.testing.assert_array_equal(
            changed[list(CHAINS_OTHER)], original[list(CHAINS_OTHER)]
        )

    def test_foot_can_pitch_without_changing_bone_lengths(self):
        original = anatomy.REST.copy() + [0, 4, 0.91]
        chain, foot = (4, 5, 6), anatomy.FEET[0]
        changed = _pose(original, chain, foot, np.zeros(3), np.array([0.45, 0.0, 0.0]))
        self.assertGreater(
            np.ptp(changed[list(foot), 2] - original[list(foot), 2]), 0.01
        )
        for first in foot:
            for second in foot:
                self.assertAlmostEqual(
                    np.linalg.norm(original[first] - original[second]),
                    np.linalg.norm(changed[first] - changed[second]),
                    places=6,
                )

    def test_relative_pitch_uses_flat_shoe_as_reference(self):
        from shoe_pose_sequence import _relative_pitch_lift

        heel, tip = np.array([0.0, 0.0]), np.array([100.0, 0.0])
        self.assertAlmostEqual(_relative_pitch_lift(heel, tip, 0.0, 0.25), 0.0)
        self.assertGreater(
            _relative_pitch_lift(heel, np.array([100.0, 30.0]), 0.0, 0.25), 0.05
        )
        self.assertLess(
            _relative_pitch_lift(heel, np.array([100.0, -30.0]), 0.0, 0.25), -0.05
        )

    def test_outline_length_uses_rig_length_and_keeps_outline_direction(self):
        from shoe_pose_sequence import _bone_tip_target

        pose = anatomy.REST.copy() + [0, 4, 0.91]
        data = {
            "camera_origin": np.zeros((1, 3)),
            "camera_axes": np.eye(3)[None],
            "focal": np.ones(1),
            "size": np.array([1920, 1080]),
        }
        heel = np.array([100.0, 200.0])
        outline = np.array([300.0, 200.0])
        target = _bone_tip_target(data, 0, pose, anatomy.FEET[0], heel, outline)
        self.assertGreater(target[0], heel[0])
        self.assertLess(target[0], outline[0])
        self.assertEqual(target[1], heel[1])

    def test_no_shoe_shin_observation_leaves_motion_unchanged(self):
        xyz = np.broadcast_to(
            anatomy.REST + [0, 4, 0.91], (4, 1, len(anatomy.NAMES), 3)
        ).copy()
        data = {
            "xyz": xyz,
            "actor_ids": np.array([0]),
            "cuts": np.array([0]),
            "camera_origin": np.zeros((4, 3)),
            "camera_axes": np.tile(np.eye(3), (4, 1, 1)),
            "focal": np.ones(4),
            "size": np.array([1920, 1080]),
            "fps": np.array(24.0),
        }
        result = fit_shoe_pose_sequences(data, [{} for _ in xyz])
        np.testing.assert_allclose(result["xyz"], xyz)
        self.assertFalse(result["shoe_pose_inferred"].any())

    def test_disjoint_observations_are_processed_in_each_shot(self):
        from screenfit import project

        xyz = np.broadcast_to(
            anatomy.REST + [0, 4, 0.91], (10, 1, len(anatomy.NAMES), 3)
        ).copy()
        data = {
            "xyz": xyz,
            "actor_ids": np.array([0]),
            "cuts": np.array([0, 5]),
            "camera_origin": np.zeros((10, 3)),
            "camera_axes": np.tile(np.eye(3), (10, 1, 1)),
            "focal": np.ones(10),
            "size": np.array([1920, 1080]),
            "fps": np.array(24.0),
        }
        projected, _ = project(data, xyz)
        pages = []
        for frame in range(10):
            page = {"actors": {"0": {}}, "cut": frame == 5}
            if frame in (1, 2, 3, 6, 7, 8):
                pixel = projected[frame, 0]
                page["shoe_tracks"] = [
                    {
                        "actor": 0,
                        "track": "a",
                        "feature": "heel",
                        "xy": pixel[31].tolist(),
                    },
                    {
                        "actor": 0,
                        "track": "a",
                        "feature": "tip",
                        "xy": ((pixel[33] + pixel[34]) / 2).tolist(),
                    },
                ]
                page["shoe_limb_centerlines"] = [
                    {"actor": 0, "track": "a", "xy": pixel[[5, 6]].tolist()}
                ]
            pages.append(page)
        result = fit_shoe_pose_sequences(data, pages)
        self.assertTrue(result["shoe_pose_inferred"][2, 0].any())
        self.assertTrue(result["shoe_pose_inferred"][7, 0].any())
        for page in pages[:5]:
            page.pop("shoe_tracks", None)
        result = fit_shoe_pose_sequences(data, pages)
        self.assertFalse(result["shoe_pose_inferred"][:5].any())
        self.assertTrue(result["shoe_pose_inferred"][7, 0].any())
        for page in pages[5:]:
            for line in list(page.get("shoe_limb_centerlines", [])):
                page["shoe_limb_centerlines"].append(dict(line, track="b"))
            for shoe in list(page.get("shoe_tracks", [])):
                page["shoe_tracks"].append(dict(shoe, track="b"))
        result = fit_shoe_pose_sequences(data, pages)
        self.assertFalse(result["shoe_pose_inferred"].any())


CHAINS_OTHER = (1, 2, 3, *anatomy.FEET[1])

if __name__ == "__main__":
    unittest.main()
