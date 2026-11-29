import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import anatomy
from direct_frame_pose import (
    PARAMETERS,
    fit_together,
    pose_objective,
    torso_order_excess,
    upright_torso_excess,
)


class TorsoObservationTests(unittest.TestCase):
    def setUp(self):
        self.origin = np.zeros(3)
        self.axes = np.eye(3)
        self.size = np.array([1920, 1080])
        self.marks = np.full((len(anatomy.REST), 2), np.nan)
        self.status = np.zeros(len(anatomy.REST), dtype=np.uint8)

    def objective(self, pose, upright=False):
        return pose_objective(
            pose, self.axes, self.origin, 1., self.size,
            self.marks, self.status, previous=pose, torso_upright=upright,
        )

    def test_upright_annotation_adds_residual_only_for_deep_tilt(self):
        centered = anatomy.REST - anatomy.REST[0]
        poses = np.stack([
            Rotation.from_euler("x", angle, degrees=True).apply(centered)
            for angle in (10, 40)
        ]) + [0, 4, 1]
        params = np.zeros((2, PARAMETERS))
        plain = self.objective(poses[0])[0](params, poses)
        marked = self.objective(poses[0], upright=True)[0](params, poses)
        np.testing.assert_array_equal(marked[0, -2:], [0, 0])
        self.assertGreater(marked[1, -2], 25)
        self.assertEqual(marked.shape[1], plain.shape[1] + 2)
        self.assertTrue((upright_torso_excess(poses[1]) >= 0).all())

    def test_torso_order_link_can_correct_reversed_body_depth(self):
        bases = {
            0: anatomy.REST + [0, 4.2, 1],
            1: anatomy.REST + [0, 4, 1],
        }
        objectives = {slot: self.objective(pose) for slot, pose in bases.items()}
        kwargs = dict(
            bases=bases, objectives=objectives, actor_ids=[4, 7],
            observed=np.stack([self.marks, self.marks]),
            status=np.stack([self.status, self.status]),
            axes=self.axes, origin=self.origin, focal=1., size=self.size,
        )
        fitted = fit_together(links=[{"torso_order": [4, 7]}], **kwargs)
        initial = torso_order_excess(bases[0], bases[1], self.axes[:, 1])
        final = torso_order_excess(fitted[0], fitted[1], self.axes[:, 1])
        self.assertGreater(initial.min(), .2)
        self.assertLess(final.max(), .002)
        self.assertLess(fitted[0][8, 1], fitted[1][8, 1])
        self.assertEqual(fit_together(links=[], **kwargs), {})

    def test_order_rejects_link_to_same_person(self):
        with self.assertRaisesRegex(ValueError, "서로 다른 두 사람"):
            fit_together(
                {}, {}, [{"torso_order": [4, 4]}], [4],
                self.marks[None], self.status[None],
                self.axes, self.origin, 1., self.size,
            )

    def test_known_person_offstage_does_not_create_an_inactive_pose(self):
        self.assertEqual(
            fit_together(
                {}, {}, [{"torso_order": [4, 7]}], [4, 7],
                self.marks[None], self.status[None],
                self.axes, self.origin, 1., self.size,
            ), {},
        )


if __name__ == "__main__":
    unittest.main()
