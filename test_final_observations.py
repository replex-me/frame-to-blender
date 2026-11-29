import unittest

import numpy as np

import anatomy as A
from final_observations import (
    filter_conflicting_hand_links,
    fit_final_observations,
    prepare_observations,
)
from screenfit import project


class FinalObservationTests(unittest.TestCase):
    def test_conflicting_contact_is_rejected_without_mutating_page(self):
        page = {
            "actors": {
                "0": {"28": [250, 100, "visible"], "13": [240, 105, "visible"]},
                "1": {},
            },
            "links": [{"hands": [[0, 28], [1, 35]], "touch_xy": [20, 20]}],
        }
        accepted, rejected = filter_conflicting_hand_links(page)
        self.assertEqual(accepted, [])
        self.assertEqual(rejected, [0])
        self.assertEqual(len(page["links"]), 1)

    def test_untrusted_marker_is_ignored_without_deleting_source(self):
        link = {"hands": [[0, 28], [1, 35]], "touch_xy": [20, 20]}
        page = {
            "frame": 0,
            "actors": {
                "0": {"28": [250, 100, "visible"], "13": [240, 105, "visible"]},
                "1": {},
            },
            "links": [link],
            "untrusted_landmarks": {"0": [28]},
        }
        usable, conflicts = prepare_observations([page])
        self.assertEqual(usable[0]["links"], [link])
        self.assertNotIn("28", usable[0]["actors"]["0"])
        self.assertIn("28", page["actors"]["0"])
        self.assertEqual(conflicts.shape, (0, 2))

    def test_unmarked_hand_does_not_fabricate_conflict(self):
        link = {"hands": [[0, 28], [1, 35]], "touch_xy": [20, 20]}
        page = {
            "actors": {"0": {"28": [250, 100, "visible"]}, "1": {}},
            "links": [link],
        }
        self.assertEqual(filter_conflicting_hand_links(page), ([link], []))

    def test_verified_contact_ray_fits_both_arms_with_fixed_lengths(self):
        from ray_contact_sequence import fit_ray_contacts

        count = 7
        pose = A.REST + [0, 4, 1]
        xyz = np.broadcast_to(pose, (count, 2, len(A.NAMES), 3)).copy()
        xyz[:, 1] += [0.35, 0, 0]
        data = dict(
            xyz=xyz,
            actor_ids=np.arange(2),
            status=np.zeros(xyz.shape[:-1], np.uint8),
            camera_origin=np.zeros((count, 3)),
            camera_axes=np.broadcast_to(np.eye(3), (count, 3, 3)),
            focal=np.ones(count),
            size=np.array([640, 360]),
            fps=24.0,
            cuts=np.array([0]),
        )
        data["observed_px"] = project(data, xyz)[0]
        data["projected_px"] = data["observed_px"].copy()
        left, right = A.PALMS[0][0], A.PALMS[1][0]
        pixel = (
            data["projected_px"][0, 0, left] + data["projected_px"][0, 1, right]
        ) / 2
        pages = [
            {
                "actors": {"0": {}, "1": {}},
                "links": [
                    {
                        "hands": [[0, left], [1, right]],
                        "touch_xy": pixel.tolist(),
                        "touch_xy_verified": True,
                    }
                ],
            }
            for _ in range(count)
        ]
        out = fit_ray_contacts(data, pages)
        for actor, joint in ((0, left), (1, right)):
            self.assertLess(
                np.linalg.norm(out["projected_px"][3, actor, joint] - pixel),
                np.linalg.norm(data["projected_px"][3, actor, joint] - pixel),
            )
        for a, b in ((11, 12), (12, 13), (14, 15), (15, 16)):
            np.testing.assert_allclose(
                np.linalg.norm(out["xyz"][:, :, a] - out["xyz"][:, :, b], axis=-1),
                np.linalg.norm(xyz[:, :, a] - xyz[:, :, b], axis=-1),
                atol=1e-6,
            )

    def test_two_pairs_have_independent_simultaneous_verified_contacts(self):
        from ray_contact_sequence import fit_ray_contacts

        count = 7
        pose = A.REST + [0, 4, 1]
        xyz = np.broadcast_to(pose, (count, 4, len(A.NAMES), 3)).copy()
        xyz[:, 1] += [0.3, 0, 0]
        xyz[:, 2] += [1.0, 0, 0]
        xyz[:, 3] += [1.3, 0, 0]
        data = dict(
            xyz=xyz,
            actor_ids=np.arange(4),
            status=np.zeros(xyz.shape[:-1], np.uint8),
            camera_origin=np.zeros((count, 3)),
            camera_axes=np.broadcast_to(np.eye(3), (count, 3, 3)),
            focal=np.ones(count),
            size=np.array([640, 360]),
            fps=24.0,
            cuts=np.array([0]),
        )
        data["observed_px"] = project(data, xyz)[0]
        data["projected_px"] = data["observed_px"].copy()
        left, right = A.PALMS[0][0], A.PALMS[1][0]
        links = []
        for first, second in ((0, 1), (2, 3)):
            target = (
                data["projected_px"][0, first, left]
                + data["projected_px"][0, second, right]
            ) / 2
            links.append(
                {
                    "hands": [[first, left], [second, right]],
                    "touch_xy": target.tolist(),
                    "touch_xy_verified": True,
                }
            )
        pages = [
            {"actors": {str(i): {} for i in range(4)}, "links": links}
            for _ in range(count)
        ]
        result = fit_ray_contacts(data, pages)
        for actor, joint in ((0, left), (1, right), (2, left), (3, right)):
            self.assertGreater(
                np.linalg.norm(result["xyz"][3, actor, joint] - xyz[3, actor, joint]),
                1e-4,
            )

    def test_simultaneous_contacts_on_opposite_arms_do_not_overwrite(self):
        from ray_contact_sequence import fit_ray_contacts

        count = 7
        pose = A.REST + [0, 4, 1]
        xyz = np.broadcast_to(pose, (count, 3, len(A.NAMES), 3)).copy()
        xyz[:, 1] += [0.3, 0, 0]
        xyz[:, 2] += [-0.3, 0, 0]
        data = dict(
            xyz=xyz,
            actor_ids=np.arange(3),
            status=np.zeros(xyz.shape[:-1], np.uint8),
            camera_origin=np.zeros((count, 3)),
            camera_axes=np.broadcast_to(np.eye(3), (count, 3, 3)),
            focal=np.ones(count),
            size=np.array([640, 360]),
            fps=24.0,
            cuts=np.array([0]),
        )
        data["observed_px"] = project(data, xyz)[0]
        data["projected_px"] = data["observed_px"].copy()
        left, right = A.PALMS[0][0], A.PALMS[1][0]
        links = []
        for first, j, second, k in ((0, left, 1, right), (0, right, 2, left)):
            target = (
                data["projected_px"][0, first, j] + data["projected_px"][0, second, k]
            ) / 2
            links.append(
                {
                    "hands": [[first, j], [second, k]],
                    "touch_xy": target.tolist(),
                    "touch_xy_verified": True,
                }
            )
        pages = [
            {"actors": {str(i): {} for i in range(3)}, "links": links}
            for _ in range(count)
        ]
        result = fit_ray_contacts(data, pages)
        for joint in (left, right):
            self.assertGreater(
                np.linalg.norm(result["xyz"][3, 0, joint] - xyz[3, 0, joint]), 1e-4
            )

    def test_interpolated_links_are_not_used_by_initial_pose_fit(self):
        link = {"hands": [[0, 28], [1, 35]], "touch_xy": [20, 20]}
        page = {
            "frame": 0,
            "actors": {"0": {}, "1": {}},
            "links": [link],
            "interpolated": True,
        }
        prepared, conflicts = prepare_observations([page])
        self.assertEqual(prepared[0]["links"], [])
        self.assertEqual(page["links"], [link])
        self.assertEqual(conflicts.shape, (0, 2))

    def test_free_text_cannot_enable_verified_contact(self):
        from ray_contact_sequence import fit_ray_contacts

        count = 7
        pose = A.REST + [0, 4, 1]
        xyz = np.broadcast_to(pose, (count, 2, len(A.NAMES), 3)).copy()
        xyz[:, 1] += [0.3, 0, 0]
        data = dict(
            xyz=xyz,
            actor_ids=np.arange(2),
            status=np.zeros(xyz.shape[:-1], np.uint8),
            camera_origin=np.zeros((count, 3)),
            camera_axes=np.broadcast_to(np.eye(3), (count, 3, 3)),
            focal=np.ones(count),
            size=np.array([640, 360]),
            fps=24.0,
            cuts=np.array([0]),
        )
        data["observed_px"] = project(data, xyz)[0]
        data["projected_px"] = data["observed_px"].copy()
        left, right = A.PALMS[0][0], A.PALMS[1][0]
        target = (
            data["projected_px"][0, 0, left] + data["projected_px"][0, 1, right]
        ) / 2
        link = {
            "hands": [[0, left], [1, right]],
            "touch_xy": target.tolist(),
            "touch_xy_provenance": "not visually reviewed",
        }
        pages = [{"actors": {"0": {}, "1": {}}, "links": [link]} for _ in range(count)]
        result = fit_ray_contacts(data, pages)
        np.testing.assert_array_equal(result["xyz"], xyz)

    def test_interpolated_pages_do_not_count_as_verified_contact_evidence(self):
        from ray_contact_sequence import fit_ray_contacts

        count = 7
        pose = A.REST + [0, 4, 1]
        xyz = np.broadcast_to(pose, (count, 2, len(A.NAMES), 3)).copy()
        xyz[:, 1] += [0.3, 0, 0]
        data = dict(
            xyz=xyz,
            actor_ids=np.arange(2),
            status=np.zeros(xyz.shape[:-1], np.uint8),
            camera_origin=np.zeros((count, 3)),
            camera_axes=np.broadcast_to(np.eye(3), (count, 3, 3)),
            focal=np.ones(count),
            size=np.array([640, 360]),
            fps=24.0,
            cuts=np.array([0]),
        )
        data["observed_px"] = project(data, xyz)[0]
        data["projected_px"] = data["observed_px"].copy()
        left, right = A.PALMS[0][0], A.PALMS[1][0]
        target = (
            data["projected_px"][0, 0, left] + data["projected_px"][0, 1, right]
        ) / 2
        link = {
            "hands": [[0, left], [1, right]],
            "touch_xy": target.tolist(),
            "touch_xy_verified": True,
        }
        pages = [
            {"actors": {"0": {}, "1": {}}, "links": [link], "interpolated": bool(i % 2)}
            for i in range(count)
        ]
        result = fit_ray_contacts(data, pages)
        np.testing.assert_array_equal(result["xyz"], xyz)

    def test_contact_sequence_preserves_fixed_arm_lengths_and_feet(self):
        count = 12
        pose = A.REST + [0, 4, 1]
        xyz = np.broadcast_to(pose, (count, 2, len(A.NAMES), 3)).copy()
        xyz[:, 1] += [0.4, 0, 0]
        data = dict(
            xyz=xyz,
            actor_ids=np.arange(2),
            status=np.zeros(xyz.shape[:-1], np.uint8),
            camera_origin=np.zeros((count, 3)),
            camera_axes=np.broadcast_to(np.eye(3), (count, 3, 3)),
            focal=np.ones(count),
            size=np.array([640, 360]),
            fps=24.0,
            cuts=np.array([0]),
        )
        data["observed_px"] = project(data, xyz)[0]
        data["projected_px"] = data["observed_px"].copy()
        data["landmark_origin"] = np.zeros(xyz.shape[:-1], np.uint8)
        j, k = A.PALMS[0][0], A.PALMS[1][0]
        pixel = (data["observed_px"][0, 0, j] + data["observed_px"][0, 1, k]) / 2
        pages = [
            {
                "actors": {"0": {}, "1": {}},
                "links": [{"hands": [[0, j], [1, k]], "touch_xy": pixel.tolist()}],
            }
            for _ in range(count)
        ]
        result = fit_final_observations(data, pages)
        for a, b in ((11, 12), (12, 13), (14, 15), (15, 16)):
            np.testing.assert_allclose(
                np.linalg.norm(
                    result["xyz"][:, :, a] - result["xyz"][:, :, b], axis=-1
                ),
                np.linalg.norm(xyz[:, :, a] - xyz[:, :, b], axis=-1),
                atol=1e-6,
            )
        np.testing.assert_allclose(
            result["xyz"][:, :, np.asarray(A.FEET).ravel()],
            xyz[:, :, np.asarray(A.FEET).ravel()],
        )
        self.assertLess(
            np.linalg.norm(result["xyz"][5, 0, j] - result["xyz"][5, 1, k]),
            np.linalg.norm(xyz[5, 0, j] - xyz[5, 1, k]),
        )


if __name__ == "__main__":
    unittest.main()
