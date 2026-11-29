import unittest

import numpy as np

import anatomy as A
from direct_frame_pose import VISIBLE_ERROR_PX, centerline_offsets
from lower_body import correct_lower_body
from screenfit import project


class ObservedShinTests(unittest.TestCase):
    def fixture(self):
        xyz = np.tile(A.REST, (9, 1, 1, 1))
        xyz[..., 2] += .95
        # Move the observed shin across the other leg. The measured samples
        # support the crossing and should never be relabelled by screen order.
        xyz[:, 0, 5, 0] = -.04
        xyz[:, 0, 5, 1] = -.24
        xyz[:, 0, 6, 0] = -.05
        foot = list(A.FEET[0])
        xyz[:, 0, foot, 0] += -.05 - A.REST[6, 0]
        data = {
            "xyz": xyz,
            "size": np.array([1920, 1080]),
            "camera_origin": np.tile([0, -5, 0], (9, 1)),
            "camera_axes": np.tile(np.eye(3), (9, 1, 1)),
            "focal": np.ones(9),
            "status": np.zeros(xyz.shape[:-1], dtype=np.uint8),
            "actor_ids": np.array([7]),
            "cuts": np.array([0]),
        }
        pixel, _ = project(data, xyz)
        data["projected_px"] = pixel
        data["observed_px"] = pixel.copy()
        knee, ankle = pixel[0, 0, [5, 6]]
        xy = [(.7 * knee + .3 * ankle + [-28, 0]).tolist(),
              (.3 * knee + .7 * ankle + [-28, 0]).tolist()]
        pages = [
            {"limb_centerlines": {"7": [{"joints": [5, 6], "xy": xy, "sigma_px": 8}]}}
            for _ in xyz
        ]
        return data, pages

    def test_improves_measured_crossing_preserves_both_bones_and_shoe(self):
        data, pages = self.fixture()
        result = correct_lower_body(data, pages)
        original, corrected = data["xyz"], result["xyz"]
        changed = np.flatnonzero(np.any(original != corrected, axis=(1, 2, 3)))
        self.assertGreater(len(changed), 0)
        self.assertGreater(original[4, 0, 6, 0], original[4, 0, 3, 0])
        self.assertLess(corrected[4, 0, 6, 0], corrected[4, 0, 3, 0])
        unaffected = np.setdiff1d(np.arange(original.shape[-2]), [5, 6, *A.FEET[0]])
        np.testing.assert_array_equal(corrected[..., unaffected, :], original[..., unaffected, :])
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(corrected[..., 4:7, :], axis=-2), axis=-1),
            np.linalg.norm(np.diff(original[..., 4:7, :], axis=-2), axis=-1),
            atol=1e-7,
        )
        foot = list(A.FEET[0])
        np.testing.assert_allclose(
            corrected[..., foot, :] - corrected[..., 6:7, :],
            original[..., foot, :] - original[..., 6:7, :],
        )
        np.testing.assert_array_equal(corrected[..., [6, *foot], 2], original[..., [6, *foot], 2])
        pixels, _ = project(result, corrected)
        np.testing.assert_allclose(result["projected_px"], pixels)

    def test_keeps_declared_foot_contact_and_measured_knee_error_within_tolerance(self):
        data, pages = self.fixture()
        heel, *_ = A.FEET[0]
        for page in pages:
            page["floor_contacts"] = {"7": [heel]}
        data["status"][:, 0, 5] = 1
        result = correct_lower_body(data, pages)
        unaffected = [6, *A.FEET[0]]
        np.testing.assert_array_equal(result["xyz"][..., unaffected, :], data["xyz"][..., unaffected, :])
        errors = result["projected_px"][..., 5, :] - data["observed_px"][..., 5, :]
        self.assertTrue((np.linalg.norm(errors, axis=-1) <= VISIBLE_ERROR_PX + 1e-3).all())

    def test_preserves_a_fit_supported_by_the_only_available_observation(self):
        data, pages = self.fixture()
        knee, ankle = data["projected_px"][0, 0, [5, 6]]
        samples = np.stack([(.7 * knee + .3 * ankle), (.3 * knee + .7 * ankle)])
        for page in pages:
            page["limb_centerlines"]["7"][0]["xy"] = samples.tolist()
        result = correct_lower_body(data, pages)
        np.testing.assert_array_equal(result["xyz"], data["xyz"])

    def test_transition_caps_only_added_motion_and_respects_cut(self):
        data, pages = self.fixture()
        pages[0] = {}
        pages[8] = {}
        data["cuts"] = [0, 4]
        result = correct_lower_body(data, pages)
        motion = result["projected_px"][:, 0, [5, 6]] - data["projected_px"][:, 0, [5, 6]]
        np.testing.assert_array_equal(motion[[0, 8]], 0)
        self.assertTrue((np.linalg.norm(motion[[1, 3, 4, 7]], axis=-1) <= 8.01).all())
        self.assertTrue((np.linalg.norm(np.diff(motion, axis=0), axis=-1) <= 16.01).all())
        line = pages[4]["limb_centerlines"]["7"][0]
        samples = np.asarray(line["xy"])
        for frame in (2, 6):
            knee, ankle = result["projected_px"][frame, 0, [5, 6]]
            self.assertLess(np.linalg.norm(centerline_offsets(knee, ankle, samples)), 39.0)


if __name__ == "__main__":
    unittest.main()
