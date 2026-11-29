import unittest

import numpy as np

from shoe_association import review_shoe_associations


def item(xy):
    return {"xy": np.array(xy, dtype=float), "method": "direct"}


class ShoeAssociationTests(unittest.TestCase):
    def test_conflicting_anatomical_marks_remain_unresolved(self):
        tracks = {
            (7, 0, "shoe", "heel"): {0: item([100, 200]), 1: item([101, 200])},
            (7, 0, "shoe", "tip"): {0: item([200, 200]), 1: item([201, 200])},
        }
        pages = [
            {"actors": {"7": {"38": [102, 201, "visible"]}}},
            {"actors": {"7": {"31": [103, 200, "visible"]}}},
        ]
        review = review_shoe_associations(pages, tracks)[(7, 0, "shoe")]
        self.assertTrue(review["conflict"])
        self.assertIsNone(review["resolved_side"])
        self.assertEqual(review["observed_sides"], [0, 1])

    def test_inferred_marks_cannot_select_a_side(self):
        tracks = {
            (7, 0, "shoe", "heel"): {0: item([100, 200])},
            (7, 0, "shoe", "tip"): {0: item([200, 200])},
        }
        page = {
            "actors": {"7": {"38": [102, 201, "contour"]}},
            "interpolated_landmarks": {"7": [38]},
        }
        review = review_shoe_associations([page], tracks)[(7, 0, "shoe")]
        self.assertEqual(review["observed_sides"], [])
        self.assertIsNone(review["resolved_side"])

    def test_shin_centerline_and_heel_identify_same_side(self):
        tracks = {
            (7, 0, "shoe", "heel"): {0: item([100, 200])},
            (7, 0, "shoe", "tip"): {0: item([220, 200])},
        }
        page = {
            "actors": {"7": {"38": [102, 201, "visible"]}},
            "limb_centerlines": {
                "7": [{"joints": [2, 3], "xy": [[115, 50], [105, 140]]}]
            },
        }
        review = review_shoe_associations([page], tracks)[(7, 0, "shoe")]
        self.assertEqual(review["resolved_side"], 1)
        self.assertEqual({x["kind"] for x in review["evidence"]}, {"heel", "shin"})


if __name__ == "__main__":
    unittest.main()


class ArchiveAssignmentTests(unittest.TestCase):
    def test_historical_side_requires_a_unique_direct_match(self):
        from shoe_association import record_track_assignments

        data = {
            "xyz": np.zeros((1, 1, 42, 3)),
            "actor_ids": np.array([7]),
            "shoe_track_px": np.full((1, 1, 2, 3, 2), np.nan),
            "shoe_track_origin": np.zeros((1, 1, 2, 3), dtype=np.uint8),
        }
        data["shoe_track_px"][0, 0, 1, 0] = [100, 200]
        data["shoe_track_origin"][0, 0, 1, 0] = 1
        tracks = {
            (7, 0, "shoe", "heel"): {0: item([100, 200])},
            (7, 0, "shoe", "tip"): {0: item([200, 200])},
        }
        pages = [{"actors": {"7": {"38": [100, 200, "visible"]}}}]
        result = record_track_assignments(data, tracks, pages)
        self.assertEqual(result["shoe_track_name"][0, 0, 1], "shoe")
        self.assertEqual(result["shoe_track_assignment_status"][0, 0, 1], 2)
        data["shoe_track_px"][0, 0, 0, 0] = [100, 200]
        data["shoe_track_origin"][0, 0, 0, 0] = 1
        result = record_track_assignments(data, tracks, pages)
        self.assertTrue((result["shoe_track_name"] == "").all())
