import unittest

import numpy as np

import anatomy
from articulated_tracks import fit_articulated_tracks
from bend_candidates import observation_reliability
from screenfit import project


class TrackTests(unittest.TestCase):
    def test_isolated_wrong_mark_is_downweighted_but_real_sustained_step_is_kept(self):
        baseline = np.zeros((9, 2))
        marked = baseline.copy()
        marked[2] = [200, -150]
        marked[5:] = [120, 25]
        confidence = observation_reliability(
            marked, np.ones(9, bool), baseline, np.full(9, 5)
        )
        self.assertLess(confidence[2], 0.01)
        np.testing.assert_equal(confidence[5:], 1)

    def test_hidden_knee_moves_with_planted_foot_across_gap_and_stops_at_cut(self):
        count = 18
        xyz = np.broadcast_to(
            anatomy.REST + [0, 4, 1], (count, 1, len(anatomy.NAMES), 3)
        ).copy()
        hip, knee, ankle = (4, 5, 6)
        # Reflect the knee about the hip-ankle line: exact lengths, impossible flicker.
        xyz[:, :, knee, 0] += 0.10
        xyz[4:7, :, knee, 0] -= 0.20
        xyz[10:, :, knee, 0] -= 0.20
        data = dict(
            xyz=xyz,
            status=np.ones(xyz.shape[:-1], np.uint8),
            fps=24.0,
            cuts=np.array([0, 10]),
            actor_ids=np.array([0]),
            camera_origin=np.zeros((count, 3)),
            camera_axes=np.broadcast_to(np.eye(3), (count, 3, 3)),
            size=np.array([640, 360]),
            focal=np.ones(count),
        )
        xy, _ = project(data, xyz)
        data.update(
            observed_px=xy.copy(),
            projected_px=xy,
            landmark_origin=data["status"].copy(),
        )
        data["observed_px"][4:7, 0, knee] = np.nan
        data["status"][4:7, 0, knee] = 0
        data["landmark_origin"][4:7, 0, knee] = 0
        pages = [
            dict(actors={"0": {}}, floor_contacts={"0": [anatomy.FEET[0][0]]})
            for _ in xyz
        ]
        result = fit_articulated_tracks(data, pages)["xyz"]
        self.assertLess(np.max(abs(np.diff(result[:10, 0, knee, 0]))), 0.04)
        np.testing.assert_allclose(result[10:, 0, knee], xyz[10:, 0, knee], atol=0.003)
        np.testing.assert_allclose(
            result[:, 0, ankle, 2], xyz[:, 0, ankle, 2], atol=0.0002
        )
        for a, b in ((hip, knee), (knee, ankle)):
            np.testing.assert_allclose(
                np.linalg.norm(result[:, 0, a] - result[:, 0, b], axis=1),
                np.linalg.norm(xyz[:, 0, a] - xyz[:, 0, b], axis=1),
                atol=1e-6,
            )
