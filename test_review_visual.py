import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from review_visual import make_details, origin


class ReviewVisualTests(unittest.TestCase):
    def test_origin_respects_evidence_provenance(self):
        page = {"machine_proposals": {"0": [2]}, "tracked_and_reviewed": {"0": [3]}}
        self.assertEqual(origin(page, "0", 2, "visible"), "machine")
        self.assertEqual(origin(page, "0", 3, "visible"), "tracked")
        self.assertEqual(origin(page, "0", 4, "contour"), "contour")

    def test_each_person_has_same_source_crop_and_original_is_untouched(self):
        original = np.full((100, 120, 3), 80, dtype=np.uint8)
        snapshot = original.copy()
        projection = np.full((1, 2, 42, 2), np.nan)
        projection[0, 0, [0, 4, 5, 6]] = [[30, 20], [30, 30], [30, 50], [30, 70]]
        projection[0, 1, [0, 4, 5, 6]] = [[80, 20], [80, 30], [80, 50], [80, 70]]
        page = {
            "actors": {
                "0": {"0": [30, 20, "visible"], "5": [30, 50, "contour"]},
                "1": {"0": [80, 20, "visible"], "5": [80, 50, "visible"]},
            }
        }
        data = {"actor_ids": np.array([0, 1]), "projected_px": projection}
        with tempfile.TemporaryDirectory() as directory:
            paths = make_details(Path(directory), 0, page, data, original, "left_leg")
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(cv2.imread(str(path)) is not None for path in paths))
            np.testing.assert_array_equal(original, snapshot)

    def test_full_review_shows_unmarked_people_above_registered_overlay(self):
        image = np.full((90, 120, 3), 60, np.uint8)
        points = np.full((1, 2, 42, 2), np.nan)
        points[0, 0, [0, 1]] = [[30, 35], [35, 55]]
        points[0, 1, [0, 1]] = [[80, 35], [85, 55]]
        page = {
            "actors": {"0": {}, "1": {}},
            "links": [{"hands": [[0, 28], [1, 35]], "touch_xy": [54, 42]}],
        }
        data = {"actor_ids": np.array([0, 1]), "projected_px": points}
        with tempfile.TemporaryDirectory() as directory:
            paths = make_details(Path(directory), 0, page, data, image, "full")
            self.assertEqual(len(paths), 3)
            top, bottom = np.vsplit(cv2.imread(str(paths[-1])), 2)
            self.assertLess(np.abs(top.astype(float) - 60).mean(), 1)
            self.assertGreater(np.abs(top.astype(float) - bottom).max(), 100)
            self.assertTrue(np.all(image == 60))
