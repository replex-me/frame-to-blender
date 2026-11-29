import unittest

import numpy as np

import anatomy as A
from limb_fit import solve_limb
from trajectories import reconcile, smooth


class TrajectoryTests(unittest.TestCase):
    def test_suppresses_an_isolated_outlier_and_keeps_continuous_motion(self):
        time = np.arange(25) / 30
        expected = np.column_stack((0.4 * time, -0.2 * time, 0 * time))
        samples = expected.copy()
        samples[12, 2] += 0.45

        result = smooth(samples, np.ones(len(samples)), fps=30, seconds=0.085)

        np.testing.assert_allclose(result[:, :2], expected[:, :2], atol=1e-8)
        self.assertLess(abs(result[12, 2]), 0.06)

    def test_reconciliation_keeps_cuts_absent_people_and_bone_lengths(self):
        count = 15
        rig = A.REST + [0, 4, 1]
        xyz = np.broadcast_to(rig, (count, 1, len(rig), 3)).copy()
        xyz[3, 0, :, 0] += 0.4
        xyz[5:7] = np.nan
        xyz[10:, 0, :, 0] += 1.5

        result = reconcile(self.data(xyz, cuts=[0, 10]), [{} for _ in xyz])

        self.assertLess(abs(result["xyz"][3, 0, 0, 0] - rig[0, 0]), 0.15)
        self.assertTrue(np.isnan(result["xyz"][5:7]).all())
        np.testing.assert_allclose(result["xyz"][10:, 0, 0, 0], rig[0, 0] + 1.5)
        parent, joint = np.asarray(A.LINKS).T
        present = np.isfinite(xyz[:, 0, 0, 0])
        adjusted = result["xyz"][present, 0]
        original = xyz[present, 0]
        np.testing.assert_allclose(
            np.linalg.norm(adjusted[:, joint] - adjusted[:, parent], axis=-1),
            np.linalg.norm(original[:, joint] - original[:, parent], axis=-1),
            atol=1e-6,
        )
        self.assertTrue(np.isfinite(result["projected_px"][present]).all())

    def test_restores_observed_foot_contact_without_grounding_the_other_foot(self):
        rig = A.REST + [0, 4, 1]
        left_contact = A.FEET[0][1]
        rig[:, 2] -= rig[left_contact, 2] + 0.075
        xyz = np.broadcast_to(rig, (5, 1, len(rig), 3)).copy()
        for chain, foot in [((4, 5, 6), A.FEET[0]), ((1, 2, 3), A.FEET[1])]:
            target = xyz[:, 0, chain[-1]] + [0, 0, 0.11]
            solve_limb(xyz[:, 0], chain, target, list(foot))
        pages = [{} for _ in xyz]
        pages[2] = {"floor_contacts": {"0": [left_contact]}}

        result = reconcile(self.data(xyz, cuts=[0]), pages)["xyz"]

        self.assertAlmostEqual(result[2, 0, left_contact, 2], 0, delta=0.003)
        self.assertAlmostEqual(result[1, 0, left_contact, 2], 0.035, places=5)
        self.assertAlmostEqual(result[2, 0, A.FEET[1][1], 2], 0.035, places=5)

    @staticmethod
    def data(xyz, cuts):
        count = len(xyz)
        return {
            "xyz": xyz,
            "status": np.full(xyz.shape[:-1], 2, dtype=np.uint8),
            "fps": 30.0,
            "source_frame": np.arange(count),
            "cuts": np.asarray(cuts),
            "camera_origin": np.zeros((count, 3)),
            "camera_axes": np.broadcast_to(np.eye(3), (count, 3, 3)),
            "focal": np.ones(count),
            "size": np.array([640, 360]),
        }
