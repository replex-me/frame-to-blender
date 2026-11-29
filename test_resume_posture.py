import unittest

import numpy as np

from resume_posture import validate_base


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.job = dict(
            sha256="reencoded",
            observation_source_sha256="original",
            frames=1,
            size=[80, 60],
            fps="30",
        )
        self.pages = [{"frame": 0, "actors": {"0": {"0": [10, 15, "contour"]}}}]
        self.base = dict(
            source="original",
            source_frame=[0],
            actor_ids=[0],
            cuts=[0],
            size=[80, 60],
            fps=30,
            direct_frame=[True],
            status=np.array([[[2]]]),
            observed_px=np.array([[[[10, 15]]]]),
            landmark_origin=np.array([[[1]]]),
        )

    def test_additional_contact_evidence_can_be_applied(self):
        self.pages[0]["links"] = []
        validate_base(self.job, self.pages, [0], self.base)

    def test_changed_mark_or_provenance_requires_new_fit(self):
        self.pages[0]["actors"]["0"]["0"][0] = 9
        with self.assertRaisesRegex(ValueError, "관절 표식"):
            validate_base(self.job, self.pages, [0], self.base)
        self.pages[0]["actors"]["0"]["0"][0] = 10
        self.pages[0]["machine_proposals"] = {"0": [0]}
        with self.assertRaisesRegex(ValueError, "관절 표식"):
            validate_base(self.job, self.pages, [0], self.base)

    def test_untrusted_mark_may_be_present_or_absent_in_previous_fit(self):
        self.pages[0]["untrusted_landmarks"] = {"0": [0]}
        validate_base(self.job, self.pages, [0], self.base)
        self.base["status"][0, 0, 0] = 0
        self.base["landmark_origin"][0, 0, 0] = 0
        validate_base(self.job, self.pages, [0], self.base)

    def test_different_source_rejected(self):
        self.base["source"] = "different"
        with self.assertRaisesRegex(ValueError, "원본 영상"):
            validate_base(self.job, self.pages, [0], self.base)
