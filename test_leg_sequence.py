import unittest
import numpy as np
from anatomy import FEET, REST
from leg_sequence import fit_leg_sequences
from screenfit import project


class LegSequenceTests(unittest.TestCase):
    def scene(self):
        n = 51
        body = np.tile(REST + [0.0, 4.0, 0.905], (n, 2, 1, 1))
        data = dict(
            xyz=body,
            actor_ids=np.array([0, 1]),
            cuts=np.array([0]),
            size=np.array([960, 540]),
            fps=24.0,
            focal=np.ones(n),
            camera_axes=np.tile(np.eye(3), (n, 1, 1)),
            camera_origin=np.tile([0, 0, 1.4], (n, 1)),
            landmark_origin=np.zeros(body.shape[:3]),
            observed_px=np.full((*body.shape[:3], 2), np.nan),
        )
        data["projected_px"] = project(data, body)[0]
        return data

    def test_stationary_and_lifted_foot_remain_distinct(self):
        data = self.scene()
        body = data["xyz"]
        step = np.sin(np.linspace(0, np.pi, 23)) * 0.15
        body[14:37, 0, 6, 2] += step
        body[14:37, 0, 31:35, 2] += step[:, None]
        true = project(data, body)[0][:, 0, 33:35].mean(axis=1)
        # Erroneous pose evidence on a single frame while the foot is planted.
        hip = body[7, 0, 4].copy()
        ids = [5, 6, *FEET[0]]
        from scipy.spatial.transform import Rotation

        body[7, 0, ids] = hip + Rotation.from_euler("y", 8, degrees=True).apply(
            body[7, 0, ids] - hip
        )
        pts = {
            i: dict(xy=v, state="outline" if 14 <= i < 37 else "floor", method="direct")
            for i, v in enumerate(true)
        }
        result = fit_leg_sequences(
            data, {(0, 0, "shoe", "tip"): pts}, [{}] * len(body), {(0, 0, "shoe"): 0}
        )
        actual = result["projected_px"][:, 0, 33:35].mean(axis=1)
        self.assertLess(np.linalg.norm(actual[7] - true[7]), 3)
        self.assertGreater(actual[3, 1] - actual[25, 1], 20)
        np.testing.assert_array_equal(result["xyz"][:, 1], body[:, 1])
        for a, b in [(4, 5), (5, 6)]:
            np.testing.assert_allclose(
                np.linalg.norm(result["xyz"][:, 0, a] - result["xyz"][:, 0, b], axis=1),
                np.linalg.norm(body[:, 0, a] - body[:, 0, b], axis=1),
                atol=1e-6,
            )
        foot = result["xyz"][:, 0, list(FEET[0])]
        np.testing.assert_allclose(
            np.ptp(np.linalg.norm(foot[:, 0] - foot[:, 1], axis=1)), 0, atol=1e-6
        )

    def test_shot_and_absence_isolate_the_fit(self):
        data = self.scene()
        data["cuts"] = np.array([0, 30])
        data["xyz"][12:15, 0] = np.nan
        pts = {
            3: dict(xy=data["projected_px"][3, 0, 32], state="outline", method="direct")
        }
        labels = {(0, 0, "shoe"): 0}

        def fit():
            return fit_leg_sequences(
                data, {(0, 0, "shoe", "ball"): pts}, [{}] * 51, labels
            )["xyz"]

        baseline = fit()
        data["xyz"][30:, 0, :, 0] += 2
        data["xyz"][15:30, 0, :, 1] += 1
        changed = fit()
        np.testing.assert_allclose(changed[:12], baseline[:12], atol=1e-9)
        self.assertTrue(np.isnan(changed[12:15, 0]).all())
