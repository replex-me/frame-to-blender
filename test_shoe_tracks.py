import unittest
import numpy as np
import anatomy
from screenfit import project
from shoe_tracks import correct_track


class ShoeTracksTests(unittest.TestCase):
    def test_tracked_floor_shoe_does_not_move_other_foot(self):
        n = 6
        body = np.broadcast_to(
            anatomy.REST + [0, 4, 0.91], (n, 1, len(anatomy.NAMES), 3)
        ).copy()
        data = {
            "xyz": body,
            "camera_origin": np.tile([0, 0, 2.0], (n, 1)),
            "camera_axes": np.tile(np.eye(3), (n, 1, 1)),
            "focal": np.ones(n),
            "size": np.array([1920, 1080]),
            "fps": np.array(24.0),
        }
        original = body.copy()
        xy = project(data, body)[0]
        groups = {"ball": {i: {"xy": xy[i, 0, 32], "state": "floor"} for i in range(n)}}
        correct_track(data, body, 0, 0, groups, 0, n)
        np.testing.assert_allclose(
            body[:, 0, [1, 2, 3, *anatomy.FEET[1]]],
            original[:, 0, [1, 2, 3, *anatomy.FEET[1]]],
        )
        np.testing.assert_allclose(body[:, 0, 32, 2], 0, atol=1e-5)
        for a, b in [(4, 5), (5, 6)]:
            np.testing.assert_allclose(
                np.linalg.norm(body[:, 0, a] - body[:, 0, b], axis=-1),
                np.linalg.norm(original[:, 0, a] - original[:, 0, b], axis=-1),
                atol=1e-6,
            )


if __name__ == "__main__":
    unittest.main()


class ShoeConflictTests(unittest.TestCase):
    def test_two_tracked_shoes_are_never_overwritten_by_companion_inference(self):
        from unittest.mock import patch
        from shoe_tracks import fit_shoe_tracks

        n = 6
        body = np.broadcast_to(
            anatomy.REST + [0, 4, 0.91], (n, 1, len(anatomy.NAMES), 3)
        ).copy()
        d = {
            "xyz": body,
            "actor_ids": np.array([1]),
            "cuts": np.array([0]),
            "fps": np.array(24.0),
            "camera_origin": np.tile([0, 0, 2.0], (n, 1)),
            "camera_axes": np.tile(np.eye(3), (n, 1, 1)),
            "focal": np.ones(n),
            "size": np.array([1920, 1080]),
        }
        d["projected_px"] = project(d, body)[0]
        tracks = {}
        for side, name in [("left", "a"), ("right", "b")]:
            tracks[(1, 0, name, "ball")] = {
                i: {
                    "xy": np.array([700.0, 800.0]),
                    "state": "floor",
                    "method": "direct",
                    "side": side,
                }
                for i in range(n)
            }
        with patch("shoe_tracks.correct_track"), patch(
            "shoe_tracks.support_roots", return_value=np.zeros((n, 1, 3))
        ), patch("companion_leg.bridge_companion") as bridge, patch(
            "leg_sequence.fit_leg_sequences",
            side_effect=lambda result, tracks, pages, labels: result,
        ):
            fit_shoe_tracks(d, tracks, [{} for _ in range(n)])
            bridge.assert_not_called()
