import numpy as np
from companion_leg import bridge_companion


def fixture():
    n = 9
    xyz = np.zeros((n, 1, 42, 3), float)
    xyz[:, :, 1] = [0, 4, 1.8]
    xyz[:, :, 2] = [0.12, 4, 1.0]
    xyz[:, :, 3] = [0, 4, 0.3]
    for j, p in zip(
        (38, 39, 40, 41),
        ([-0.1, 4, 0.1], [0.1, 4, 0.1], [0.2, 3.96, 0.1], [0.2, 4.04, 0.1]),
    ):
        xyz[:, :, j] = p
    xyz[1:-1, 0, 3, 0] = np.where(np.arange(7) % 2, 0.8, -0.8)
    data = {
        "xyz": xyz,
        "actor_ids": np.array([1]),
        "camera_origin": np.zeros((n, 3)),
        "camera_axes": np.tile(np.eye(3), (n, 1, 1)),
        "focal": np.ones(n),
        "size": np.array([1000, 1000]),
    }
    pages = [{"actors": {"1": {}}} for _ in range(n)]
    for i in (0, 8):
        pages[i]["actors"]["1"]["3"] = [500, 425, "visible"]
    return data, pages


def test_no_evidence_no_mutation():
    d, p = fixture()
    body = d["xyz"].copy()
    for x in p:
        x["actors"]["1"].clear()
    assert bridge_companion(d, body, 0, 0, {}, 0, 9, p) == []
    np.testing.assert_array_equal(body, d["xyz"])


def test_bridge_removes_interior_noise_and_preserves_lengths():
    d, p = fixture()
    body = d["xyz"].copy()
    old = body.copy()
    assert bridge_companion(d, body, 0, 0, {}, 0, 9, p) == [(0, 8)]
    np.testing.assert_allclose(body[:, :, 1], old[:, :, 1])
    for a, b in ((1, 2), (2, 3)):
        np.testing.assert_allclose(
            np.linalg.norm(body[:, :, a] - body[:, :, b], axis=-1),
            np.linalg.norm(old[:, :, a] - old[:, :, b], axis=-1),
            atol=1e-6,
        )
    assert np.ptp(body[:, 0, 3, 0]) < 1e-6
    offsets = body[:, 0, 38:42] - body[:, 0, 3, None]
    np.testing.assert_allclose(
        np.linalg.norm(offsets[:, 1] - offsets[:, 0], axis=1),
        np.linalg.norm(offsets[0, 1] - offsets[0, 0]),
        atol=1e-6,
    )


def test_other_shoe_and_cut_are_not_anchors():
    d, p = fixture()
    body = d["xyz"].copy()
    groups = {"tip": {0: {"xy": np.array([500, 425])}}}
    assert bridge_companion(d, body, 0, 0, groups, 0, 9, p) == []
    p[4]["cut"] = True
    assert bridge_companion(d, body, 0, 0, {}, 0, 9, p) == []
    np.testing.assert_array_equal(body, d["xyz"])


def test_observed_contact_and_other_foot_are_preserved():
    d, p = fixture()
    body = d["xyz"].copy()
    before = body.copy()
    p[4]["floor_contacts"] = {"1": [38]}
    p[8]["actors"]["1"]["3"][1] = 410
    bridge_companion(d, body, 0, 0, {}, 0, 9, p)
    np.testing.assert_allclose(body[4, 0, 38, 2], before[4, 0, 38, 2], atol=1e-5)
    np.testing.assert_array_equal(
        body[:, 0, [4, 5, 6, 31, 32, 33, 34]], before[:, 0, [4, 5, 6, 31, 32, 33, 34]]
    )


def test_machine_and_interpolated_ankles_cannot_anchor():
    d, p = fixture()
    body = d["xyz"].copy()
    p[0]["machine_proposals"] = {"1": [3]}
    p[8]["interpolated_landmarks"] = {"1": [3]}
    assert bridge_companion(d, body, 0, 0, {}, 0, 9, p) == []
    np.testing.assert_array_equal(body, d["xyz"])


import unittest


class CompanionLegTests(unittest.TestCase):
    def test_no_evidence(self):
        test_no_evidence_no_mutation()

    def test_lengths_and_no_hidden_flicker(self):
        test_bridge_removes_interior_noise_and_preserves_lengths()

    def test_cuts_and_tracked_shoe(self):
        test_other_shoe_and_cut_are_not_anchors()

    def test_floor_and_other_foot(self):
        test_observed_contact_and_other_foot_are_preserved()

    def test_machine_points_excluded(self):
        test_machine_and_interpolated_ankles_cannot_anchor()


def test_single_mislabeled_ankle_does_not_pull_bridge_to_other_shoe():
    d, p = fixture()
    body = d["xyz"].copy()
    p[4]["actors"]["1"]["3"] = [700, 425, "visible"]
    p[3]["actors"]["1"]["3"] = [500, 425, "visible"]
    p[5]["actors"]["1"]["3"] = [500, 425, "visible"]
    bridge_companion(d, body, 0, 0, {}, 0, 9, p)
    assert abs(body[4, 0, 3, 0]) < 0.01


CompanionLegTests.test_swapped_single_ankle = (
    lambda self: test_single_mislabeled_ankle_does_not_pull_bridge_to_other_shoe()
)
