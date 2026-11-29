import unittest
from unittest.mock import patch
import numpy as np
import anatomy
from support_sequence import correct_support_sequence, _smooth_shift


class SupportSequenceTests(unittest.TestCase):
    def test_correction_changes_gradually_and_reaches_constraint(self):
        shifts = _smooth_shift(
            35, 24, [(i, np.array([0.0, 0.0, -1.0]), 0.04) for i in range(12, 23)]
        )
        self.assertGreater(-shifts[17, 2], 0.039)
        self.assertLess(np.max(np.linalg.norm(np.diff(shifts, axis=0), axis=1)), 0.02)
        self.assertLess(np.linalg.norm(shifts[0]), 0.02)

    def test_couple_moves_together_and_confirmed_other_foot_remains_planted(self):
        n = 24
        xyz = np.broadcast_to(
            anatomy.REST + [0, 4, 0.91], (n, 2, len(anatomy.NAMES), 3)
        ).copy()
        xyz[:, 1, :, 0] += 0.4
        data = {
            "xyz": xyz,
            "actor_ids": np.array([0, 1]),
            "fps": 24.0,
            "cuts": np.array([0]),
        }
        pages = [
            {
                "links": [{"hands": [[0, 13], [1, 16]]}],
                "floor_contacts": {"0": [31], "1": [38]},
            }
            for _ in range(n)
        ]
        requests = {i: [(1, np.array([0.0, 0.0, -1.0]), 0.02)] for i in range(8, 16)}
        with patch("support_sequence.group_tracks", return_value=({}, {})), patch(
            "support_sequence._contacts", return_value=requests
        ):
            out = correct_support_sequence(data, {"nonempty": {}}, pages, {})
        shift = out["support_sequence_shift"]
        np.testing.assert_allclose(shift[:, 0], shift[:, 1], atol=1e-7)
        np.testing.assert_allclose(out["xyz"][:, 0, 31, 2], xyz[:, 0, 31, 2], atol=1e-4)
        np.testing.assert_allclose(out["xyz"][:, 1, 38, 2], xyz[:, 1, 38, 2], atol=1e-4)
        np.testing.assert_allclose(
            out["xyz"][:, 0, 10] - out["xyz"][:, 1, 10],
            xyz[:, 0, 10] - xyz[:, 1, 10],
            atol=1e-7,
        )


if __name__ == "__main__":
    unittest.main()


class GroundPinTests(unittest.TestCase):
    def _fixture(self, raised=0.03):
        from screenfit import project

        n = 15
        body = np.broadcast_to(
            anatomy.REST + [0, 4, 0.91], (n, 1, len(anatomy.NAMES), 3)
        ).copy()
        body[:, 0, 5, 0] += 0.25
        data = {
            "xyz": body.copy(),
            "actor_ids": np.array([0]),
            "fps": 24.0,
            "cuts": np.array([0]),
            "camera_origin": np.tile([0.0, 0.0, 2.0], (n, 1)),
            "camera_axes": np.tile(np.eye(3), (n, 1, 1)),
            "size": np.array([1920, 1080]),
            "focal": np.ones(n),
        }
        xy = project(data, body)[0]
        body[:, 0, [6, 31, 32, 33, 34], 2] += raised
        data["xyz"] = body
        tracks = {
            (0, 0, "shoe", "ball"): {
                7: {"xy": xy[7, 0, 32], "state": "floor", "method": "direct"}
            }
        }
        return data, tracks, [{} for _ in range(n)], {(0, 0, "shoe"): 0}

    def test_reachable_ground_and_lengths(self):
        from support_sequence import pin_grounded_sequence

        d, t, p, l = self._fixture()
        original = d["xyz"].copy()
        out = pin_grounded_sequence(d, t, p, l)
        self.assertAlmostEqual(float(out["xyz"][7, 0, 32, 2]), 0.0, places=5)
        np.testing.assert_allclose(
            out["projected_px"][7, 0, 32], t[(0, 0, "shoe", "ball")][7]["xy"], atol=0.02
        )
        for a, b in [(4, 5), (5, 6)]:
            np.testing.assert_allclose(
                np.linalg.norm(out["xyz"][:, 0, a] - out["xyz"][:, 0, b], axis=1),
                np.linalg.norm(original[:, 0, a] - original[:, 0, b], axis=1),
                atol=2e-6,
            )
        self.assertEqual(out["ground_pin_origin"][7, 0, 0], 1)
        self.assertEqual(out["ground_pin_origin"][0, 0, 0], 0)

    def test_lifted_state_never_gets_ground_correction(self):
        from support_sequence import pin_grounded_sequence

        d, t, p, l = self._fixture()
        t[(0, 0, "shoe", "ball")][8] = {
            "xy": t[(0, 0, "shoe", "ball")][7]["xy"],
            "state": "lifted",
            "method": "direct",
        }
        out = pin_grounded_sequence(d, t, p, l)
        np.testing.assert_array_equal(out["xyz"][8], d["xyz"][8])
        self.assertEqual(out["ground_pin_origin"][8, 0, 0], 0)


class BendGuideTests(unittest.TestCase):
    def test_near_straight_flip_is_bridged_and_real_turn_is_kept(self):
        from support_sequence import _continuous_bend_guide

        n = 60
        pose = np.broadcast_to(
            anatomy.REST + [0, 4, 0.91], (n, len(anatomy.NAMES), 3)
        ).copy()
        angle = np.linspace(0, 1.2, n)
        pose[:, 5] = pose[:, 4] + np.stack(
            (0.12 * np.sin(angle), -0.12 * np.cos(angle), np.full(n, -0.35)), axis=1
        )
        # A barely bent, spuriously reversed observation must not flip the pole.
        pose[30, 5] = pose[30, 4] + [0, 0.001, -0.35]
        target = pose[:, 4] + [0, 0, -0.75]
        guide = (
            _continuous_bend_guide(pose, target, (4, 5, 6), np.arange(n), 24.0)
            - pose[:, 4]
        )
        self.assertGreater(np.sum(guide[29] * guide[30]), 0.95)
        self.assertGreater(np.sum(guide[30] * guide[31]), 0.95)
        self.assertGreater(guide[-1, 0] - guide[0, 0], 0.65)


class TransitionTests(unittest.TestCase):
    def test_isolated_depth_anchor_has_no_one_frame_reversal(self):
        from support_sequence import support_transition

        x = support_transition(
            0, 91, np.array([45]), np.array([[0.0, 0.5, 0.0]]), [], 24
        )[:, 1]
        self.assertAlmostEqual(x[45], 0.5)
        self.assertEqual(x[0], 0.0)
        self.assertEqual(x[-1], 0.0)
        self.assertLess(abs(x[44] - 2 * x[45] + x[46]), 0.015)
