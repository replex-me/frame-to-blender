import json
import tempfile
import unittest
from pathlib import Path

import anatomy as A
from review_integrity import (
    ARTIFACTS,
    CHAINS,
    audit,
    observation_boundaries,
    prepare_review,
    record_fit,
)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class ReviewIntegrityTests(unittest.TestCase):
    def test_review_requires_all_joints_and_invalidates_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            self.check_review(Path(directory))

    def check_review(self, tmp_path):
        put(tmp_path / "job.json", {"frames": 2})
        for i in range(2):
            put(
                tmp_path / "pages" / f"{i:08}.json",
                {"frame": i, "actors": {"0": {"0": [2, 3, "visible"]}}},
            )
        for name in ARTIFACTS:
            (tmp_path / name).write_bytes(name.encode())
        record_fit(tmp_path)
        identity = audit(tmp_path)["fit_sha256"]
        assert audit(tmp_path)["state"] == "incomplete"
        for i in range(2):
            joints = {str(j): "hidden" for j in range(len(A.NAMES))}
            joints["0"] = "visible"
            chains = {
                chain: {
                    "state": "start" if i == 0 else "consistent",
                    "basis": "앞뒤 장의 자세",
                }
                for chain in CHAINS
            }
            review = {
                "frame": i,
                "fit_sha256": identity,
                "scene_reviewed": True,
                "playback_reviewed": True,
                "actors": {
                    "0": {
                        "joints": joints,
                        "chains": chains,
                        "occlusion_checks": {
                            str(j): {
                                "before_frame": None,
                                "after_frame": None,
                                "basis": "원본의 지지와 방향 확인",
                            }
                            for j in range(1, len(A.NAMES))
                        },
                    }
                },
            }
            put(tmp_path / "reviews" / f"{i:08}.json", review)
        assert audit(tmp_path)["state"] == "reviewed"
        review["actors"]["0"]["joints"].pop("5")
        put(tmp_path / "reviews" / "00000001.json", review)
        assert audit(tmp_path)["invalid_frames"] == [1]
        review["actors"]["0"]["joints"]["5"] = "uncertain"
        put(tmp_path / "reviews" / "00000001.json", review)
        assert audit(tmp_path)["state"] == "issues"
        record_fit(tmp_path)
        assert audit(tmp_path)["invalid_frames"] == [0, 1]
        put(tmp_path / "pages" / "00000001.json", {"frame": 1, "actors": {}})
        assert audit(tmp_path)["state"] == "stale"

    def test_blank_forms_preserve_existing_review_and_malformed_is_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            put(run / "job.json", {"frames": 1})
            put(
                run / "pages" / "00000000.json",
                {"frame": 0, "actors": {"0": {"2": [5, 6, "contour"]}},
                 "shoe_tracks": [{"actor": 0, "track": "shoe-a", "feature": "tip", "xy": [3, 4]}],
                 "future_observation": {"visible": True}},
            )
            for name in ARTIFACTS:
                (run / name).write_bytes(name.encode())
            record_fit(run)
            form = prepare_review(run, 0)
            record = json.loads(form.read_text())
            self.assertFalse(record["scene_reviewed"])
            self.assertFalse(record["playback_reviewed"])
            self.assertIsNone(record["actors"]["0"]["joints"]["2"])
            self.assertEqual(
                record["source_observations"]["actors"]["0"]["2"], [5, 6, "contour"]
            )
            self.assertEqual(record["source_observations"]["shoe_tracks"][0]["xy"], [3, 4])
            self.assertTrue(record["source_observations"]["future_observation"]["visible"])
            self.assertEqual(audit(run)["invalid_frames"], [0])
            form.write_text("수정한 검수")
            prepare_review(run, 0)
            self.assertEqual(form.read_text(), "수정한 검수")
            self.assertEqual(audit(run)["invalid_frames"], [0])
            form.write_text("[]")
            self.assertEqual(audit(run)["invalid_frames"], [0])
            record["actors"]["0"] = []
            record["scene_reviewed"] = record["playback_reviewed"] = True
            put(form, record)
            self.assertEqual(audit(run)["invalid_frames"], [0])

    def test_boundaries_do_not_cross_shot_absence_or_machine_proposals(self):
        pages = [
            {"frame": 0, "actors": {"0": {"2": [1, 1, "visible"]}}},
            {"frame": 1, "actors": {"0": {}}},
            {
                "frame": 2,
                "actors": {"0": {"2": [2, 2, "visible"]}},
                "machine_proposals": {"0": [2]},
            },
            {
                "frame": 3,
                "actors": {"0": {"2": [2, 2, "visible"]}},
                "tracked_and_reviewed": {"0": [2]},
            },
            {"frame": 4, "actors": {"0": {"2": [3, 3, "contour"]}}},
            {"frame": 5, "actors": {"0": {}}, "cut": True},
            {"frame": 6, "actors": {}},
            {"frame": 7, "actors": {"0": {"2": [4, 4, "visible"]}}},
        ]
        before, after = observation_boundaries(pages)
        self.assertEqual((before[1]["0"][2], after[1]["0"][2]), (0, 4))
        self.assertEqual((before[3]["0"][2], after[3]["0"][2]), (0, 4))
        self.assertEqual((before[5]["0"][2], after[5]["0"][2]), (None, None))

    def test_hidden_joint_requires_matching_observation_boundaries_and_basis(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            put(run / "job.json", {"frames": 3})
            for i in range(3):
                marks = {"2": [1, 1, "visible"]} if i in (0, 2) else {}
                put(
                    run / "pages" / f"{i:08}.json", {"frame": i, "actors": {"0": marks}}
                )
            for name in ARTIFACTS:
                (run / name).write_bytes(name.encode())
            record_fit(run)
            form = prepare_review(run, 1)
            record = json.loads(form.read_text())
            item = record["actors"]["0"]
            self.assertEqual(
                item["occlusion_reference"]["2"], {"before_frame": 0, "after_frame": 2}
            )
            self.assertEqual(item["occlusion_checks"]["2"]["before_frame"], "")
            record["scene_reviewed"] = record["playback_reviewed"] = True
            item["joints"] = {str(j): "outside" for j in range(len(A.NAMES))}
            item["joints"]["2"] = "hidden"
            item["chains"] = {
                chain: {"state": "consistent", "basis": "원본 앞뒤 자세"}
                for chain in CHAINS
            }
            put(form, record)
            self.assertEqual(audit(run)["invalid_frames"], [1])
            item["occlusion_checks"]["2"] = {
                "before_frame": 0,
                "after_frame": 2,
                "basis": "지지발을 유지하며 다리 방향이 변함",
            }
            put(form, record)
            self.assertEqual(audit(run)["invalid_frames"], [])
            item["occlusion_checks"]["2"]["after_frame"] = 1
            put(form, record)
            self.assertEqual(audit(run)["invalid_frames"], [1])
