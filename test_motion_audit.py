import unittest

import numpy as np

import anatomy as A
from motion_audit import audit


class MotionAuditTests(unittest.TestCase):
    def test_ground_contact_reach_is_conditional_on_camera_and_foot_direction(self):
        data = self.data(2)
        j = A.FEET[1][1]
        data.update(
            camera_origin=np.tile([0.0, 0.0, 1.0], (2, 1)),
            camera_axes=np.tile(np.eye(3), (2, 1, 1)),
            focal=np.array([0.25, 0.25]),
            size=np.array([640, 360]),
            landmark_origin=np.ones(data["status"].shape, dtype=np.uint8),
        )
        data["xyz"][1, 0, 1] = [0, 1, 1]
        data["xyz"][1, 0, 2] = [0, 1, 0.6]
        data["xyz"][1, 0, 3] = [0, 1, 0.2]
        data["xyz"][1, 0, j] = [0, 1, 0.1]
        pages = [
            {},
            {
                "actors": {"0": {str(j): [320, 340, "contour"]}},
                "floor_contacts": {"0": [j]},
            },
        ]
        table, report = audit(data, pages)
        self.assertAlmostEqual(table["contact_reach_excess_m"][1, 0, j], 0.1)
        result = report["contact_reach_geometry"][0]
        self.assertAlmostEqual(result["required_hip_to_ankle_m"], 0.9)
        self.assertAlmostEqual(result["available_leg_length_m"], 0.8)
        data["landmark_origin"][1, 0, j] = 2
        table, report = audit(data, pages)
        self.assertTrue(np.isnan(table["contact_reach_excess_m"][1, 0, j]))
        self.assertEqual(report["contact_reach_geometry"], [])

    def test_flow_compares_vectors_and_prioritizes_both_observed_frames(self):
        data = self.data(5)
        data["source_flow_px"] = np.full((5, 1, len(A.NAMES), 2), np.nan)
        data["source_flow_px"][1:4, 0, 2] = [4, 0]
        data["observed_px"][1:, 0, 2, 0] = -4
        data["projected_px"][1:, 0, 2, 0] = 4
        data["cuts"] = np.array([0, 3])
        table, report = audit(data, [{} for _ in range(5)])
        self.assertEqual(table["observed_flow_difference_px"][1, 0, 2], 8)
        self.assertEqual(table["model_flow_difference_px"][1, 0, 2], 0)
        self.assertTrue(np.isnan(table["observed_flow_difference_px"][3, 0, 2]))
        self.assertTrue(np.isnan(table["model_flow_difference_px"][3, 0, 2]))
        self.assertEqual(
            report["source_review_priority"][0],
            {
                "previous_frame": 0,
                "frame": 1,
                "actor": 0,
                "joint": 2,
                "difference_px": 8.0,
            },
        )

    def test_depth_reversal_with_no_screen_motion(self):
        data = self.data(4)
        data["xyz"][1, 0, 3, 1] = 0.1
        table, _ = audit(data, [{}] * 4)
        self.assertEqual(table["acceleration_px"][2, 0, 3], 0.0)
        self.assertAlmostEqual(
            table["acceleration_m_s2"][2, 0, 3], 0.2 * data["fps"] ** 2
        )
        data["cuts"] = np.array([0, 2])
        table, _ = audit(data, [{}] * 4)
        self.assertTrue(np.isnan(table["acceleration_m_s2"][2:, 0, 3]).all())

    def test_old_data_and_missing_flow_remain_unknown(self):
        data = self.data(3)
        table, report = audit(data, [{} for _ in range(3)])
        self.assertFalse(report["source_flow_available"])
        self.assertEqual(report["source_review_priority"], [])
        self.assertTrue(np.isnan(table["model_flow_difference_px"]).all())
        data["source_flow_px"] = np.zeros((3, 1, len(A.NAMES), 2))
        data["status"][1, 0, 2] = 0
        table, _ = audit(data, [{} for _ in range(3)])
        self.assertTrue(np.isnan(table["observed_flow_difference_px"][1, 0, 2]))
        self.assertEqual(table["model_flow_difference_px"][1, 0, 2], 0)

    def test_detects_model_jump_against_stationary_source(self):
        data = self.data(6)
        data["projected_px"][3, 0, 2, 0] = 95
        table, report = audit(data, [{} for _ in range(6)])
        self.assertEqual(table["excess_displacement_px"][3, 0, 2], 95)
        self.assertEqual(table["excess_displacement_px"][4, 0, 2], 95)
        self.assertEqual(table["observed_displacement_px"][3, 0, 2], 0)
        self.assertIn(
            3,
            [
                x["frame"]
                for x in report["people"][0]["joints"][2][
                    "excess_displacement_px_largest"
                ]
            ],
        )

    def test_unobserved_spans_are_split_at_cuts_and_absence(self):
        data = self.data(8)
        data["status"][1:7, 0, 2] = 0
        data["cuts"] = np.array([0, 4])
        data["xyz"][2, 0, 0] = np.nan
        table, report = audit(data, [{} for _ in range(8)])
        gaps = report["people"][0]["joints"][2]["unobserved_spans"]
        self.assertEqual(
            gaps,
            [
                {"from": 1, "to": 1, "before": 0, "after": None},
                {"from": 3, "to": 3, "before": None, "after": None},
                {"from": 4, "to": 6, "before": None, "after": 7},
            ],
        )
        self.assertTrue(np.isnan(table["displacement_px"][4, 0, 2]))
        self.assertTrue(np.isnan(table["observed_displacement_px"][1, 0, 2]))

    def test_contact_displacement_only_when_both_frames_are_observed_contacts(self):
        data = self.data(4)
        j = A.FEET[0][1]
        data["xyz"][2, 0, j, 0] = 0.25
        pages = [{}, {"floor_contacts": {"0": [j]}}, {"floor_contacts": {"0": [j]}}, {}]
        table, _ = audit(data, pages)
        self.assertTrue(np.isnan(table["contact_displacement_m"][1, 0, j]))
        self.assertEqual(table["contact_displacement_m"][2, 0, j], 0.25)
        self.assertTrue(np.isnan(table["contact_displacement_m"][3, 0, j]))

    def test_crossed_legs_are_compared_to_source_not_assumed_wrong(self):
        data = self.data(3)
        data["observed_px"][:, 0, 5, 0] = [1, -1, 1]
        data["projected_px"][:, 0, 5, 0] = [1, -1, -1]
        table, report = audit(data, [{} for _ in range(3)])
        np.testing.assert_array_equal(
            table["left_right_order_disagreement"][:, 0, 1], [0, 0, 1]
        )
        self.assertEqual(
            report["people"][0]["left_right_order_disagreements"][1]["intervals"],
            [{"from": 2, "to": 2}],
        )

    @staticmethod
    def data(count):
        shape = (count, 1, len(A.NAMES))
        return {
            "xyz": np.zeros((*shape, 3)),
            "status": np.ones(shape, dtype=int),
            "projected_px": np.zeros((*shape, 2)),
            "observed_px": np.zeros((*shape, 2)),
            "fps": 24,
            "cuts": np.array([0]),
            "actor_ids": np.array([0]),
        }


if __name__ == "__main__":
    unittest.main()
