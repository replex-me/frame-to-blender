import unittest

import numpy as np

from posture_audit import SEGMENTS, posture_audit


class PostureAuditTests(unittest.TestCase):
    def test_pose_and_contacts_use_visible_evidence_and_actual_actor_ids(self):
        source = np.full((2, 2, 42, 2), np.nan)
        for slot in (0, 1):
            source[:, slot, 10] = [80, 80]
            source[:, slot, [28, 29, 30]] = [[100, 50], [102, 50], [100, 52]]
        source[:, 0, [2, 3]] = [[100, 120], [100, 140]]
        model = source.copy()
        model[:, 0, 3] = [120, 120]
        model[:, 1, [28, 29, 30], 1] += 40
        known = np.isfinite(source).all(-1)
        known[1, 0, 2] = False
        pages = [{"links": [{"hands": [[8, 28], [3, 28]], "touch_xy": [100, 50]}]}, {}]
        angles, index, contacts = posture_audit(
            model, source, known, [8, 3], [160, 161], pages
        )
        shin = SEGMENTS.index((2, 3))
        self.assertAlmostEqual(angles[0, 0, shin], 90)
        self.assertTrue(np.isnan(angles[1, 0, shin]))
        self.assertEqual(index[0]["worst_frame"], 160)
        contact = contacts[1]
        self.assertEqual(contact["actor"], 3)
        self.assertEqual(contact["source_contact_to_palm_hull_px"], 0)
        self.assertEqual(contact["contact_to_palm_hull_px"], 40)
        self.assertEqual(contact["relative_to_head"][0]["source_px"], 30)
        self.assertEqual(contact["relative_to_head"][0]["model_range_px"], [-12, -10])

    def test_shoe_endpoints_must_belong_to_one_foot_and_keep_direction(self):
        from posture_audit import shoe_axis_audit

        source = np.full((1, 1, 42, 2), np.nan)
        source[0, 0, [31, 33, 34]] = [[20, 10], [10, 9], [10, 11]]
        source[0, 0, [38, 40, 41]] = [[5, 10], [1, 9], [1, 11]]
        marks = [
            dict(actor=8, track="A", feature=key, xy=xy)
            for key, xy in [("heel", [5, 10]), ("tip", [10, 10])]
        ]
        report = shoe_axis_audit(source, [8], [0], [{"shoe_tracks": marks}])[0]
        left, right = report["candidates"]
        self.assertEqual(left["tip_px"], 0.0)
        self.assertEqual(right["heel_px"], 0.0)
        self.assertTrue(all(c["direction_error_deg"] == 180 for c in (left, right)))
        self.assertTrue(all(c["heel_px"] + c["tip_px"] > 0 for c in (left, right)))

    def test_shin_evidence_rejects_ambiguous_rows_before_solving(self):
        from dance import validate_shin_observations

        line = dict(actor=1, track="a", xy=[[10, 10], [10, 20]], sigma_px=4)
        page = dict(actors={"1": {}}, shoe_limb_centerlines=[line])
        validate_shin_observations(page, [100, 100], "page")
        for lines in (
            [line, line],
            [dict(line, sigma_px=0)],
            [dict(line, actor=2)],
            [dict(line, xy=[[10, 10], [100, 10]])],
        ):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                validate_shin_observations(
                    dict(page, shoe_limb_centerlines=lines), [100, 100], "page"
                )
