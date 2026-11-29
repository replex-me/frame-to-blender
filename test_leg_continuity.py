import unittest
import numpy as np

import anatomy as A
from leg_continuity import reconcile_legs, source_guided_screen
from screenfit import project


class LegContinuityTests(unittest.TestCase):
    def test_source_guidance_preserves_real_step_and_ignores_isolated_bad_mark(self):
        count = 20
        base = np.zeros((count, 1, 1, 2))
        base[:, 0, 0, 0] = np.arange(count) * 3
        base[10, 0, 0, 0] += 60
        observed = np.zeros_like(base)
        observed[:, 0, 0, 0] = np.arange(count) * 3
        observed[7, 0, 0, 0] += 100
        flow = np.zeros_like(base)
        flow[:, 0, 0, 0] = 3
        data = dict(
            projected_px=base,
            observed_px=observed,
            status=np.ones((count, 1, 1), np.uint8),
            landmark_origin=np.ones((count, 1, 1), np.uint8),
            source_flow_px=flow,
        )
        result = source_guided_screen(data, 0, 0, 0, count)
        self.assertLess(abs(result[7, 0] - 21), 5)
        self.assertLess(abs(result[10, 0] - 30), 5)
        np.testing.assert_allclose(result[-1, 0] - result[0, 0], 57, atol=5)

    def test_standing_leg_jitter_reduces_without_crossing_a_cut(self):
        n = 24
        body = np.broadcast_to(A.REST + [0, 4, 1], (n, 1, len(A.NAMES), 3)).copy()
        for frame in range(n):
            body[frame, 0, [2, 3, *A.FEET[1]], 0] += (frame % 2) * 0.035
        body[12:, 0, :, 0] += 0.3
        data = dict(
            xyz=body,
            status=np.zeros((n, 1, len(A.NAMES)), np.uint8),
            landmark_origin=np.zeros((n, 1, len(A.NAMES)), np.uint8),
            camera_axes=np.tile(np.eye(3), (n, 1, 1)),
            camera_origin=np.zeros((n, 3)),
            focal=np.ones(n),
            fps=np.array(24.0),
            size=np.array([640, 360]),
            actor_ids=np.array([0]),
            cuts=np.array([0, 12]),
        )
        data["projected_px"] = project(data, body)[0]
        pages = [{"floor_contacts": {"0": [A.FEET[1][0]]}} for _ in range(n)]
        result = reconcile_legs(data, pages)["xyz"]
        before = np.mean(np.linalg.norm(np.diff(body[:12, 0, 3], axis=0), axis=1))
        after = np.mean(np.linalg.norm(np.diff(result[:12, 0, 3], axis=0), axis=1))
        self.assertLess(after, before)
        self.assertGreater(
            np.mean(result[12:, 0, 3, 0]) - np.mean(result[:12, 0, 3, 0]), 0.25
        )
        np.testing.assert_allclose(
            result[:, 0, A.FEET[1][0], 2], body[:, 0, A.FEET[1][0], 2], atol=1e-5
        )
        for a, b in [(1, 2), (2, 3)]:
            np.testing.assert_allclose(
                np.linalg.norm(result[:, 0, a] - result[:, 0, b], axis=1),
                np.linalg.norm(body[:, 0, a] - body[:, 0, b], axis=1),
                atol=1e-5,
            )
