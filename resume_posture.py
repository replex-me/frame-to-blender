"""Reconcile a saved camera and articulated motion against the same landmark track."""

from fractions import Fraction
from pathlib import Path
import tempfile

import numpy as np


def validate_base(job, pages, direct, data):
    source = str(data["source"])
    if source != job["sha256"] and source != job.get("observation_source_sha256"):
        raise ValueError(
            "기존 모형과 관측자료의 원본 영상이 다릅니다. 전체 계산을 사용하세요."
        )
    n = job["frames"]
    ids = sorted({int(who) for page in pages for who in page["actors"]})
    cuts = sorted({0} | {page["frame"] for page in pages if page.get("cut")})
    if not (
        np.array_equal(data["size"], job["size"])
        and np.isclose(
            float(data["fps"]), float(Fraction(job["fps"])), rtol=0, atol=1e-5
        )
        and np.array_equal(data["source_frame"], np.arange(n))
        and np.array_equal(data["actor_ids"], ids)
        and np.array_equal(data["cuts"], cuts)
        and np.array_equal(np.flatnonzero(data["direct_frame"]), direct)
    ):
        raise ValueError(
            "프레임·카메라 규격·인물 또는 장면 구성이 달라 전체 계산이 필요합니다."
        )
    slots = {a: i for i, a in enumerate(ids)}
    for frame in direct:
        row = pages[frame]
        expected = np.zeros_like(data["status"][frame])
        pixels = np.full(expected.shape + (2,), np.nan)
        origins = np.zeros_like(expected)
        for who, marks in row["actors"].items():
            slot = slots[int(who)]
            for j, (x, y, state) in marks.items():
                joint = int(j)
                expected[slot, joint] = 1 if state == "visible" else 2
                pixels[slot, joint] = (x, y)
                origins[slot, joint] = 1
            for key, code in [
                ("machine_proposals", 3),
                ("tracked_and_reviewed", 2),
                ("interpolated_landmarks", 4),
            ]:
                for j in row.get(key, {}).get(who, []):
                    if expected[slot, j]:
                        origins[slot, j] = code
        ignored = np.zeros_like(expected, dtype=bool)
        for who, joints in row.get("untrusted_landmarks", {}).items():
            if int(who) in slots:
                ignored[slots[int(who)], joints] = True
        mask = (expected > 0) & ~ignored
        if not (
            np.array_equal(expected[~ignored], data["status"][frame][~ignored])
            and np.array_equal(
                origins[~ignored], data["landmark_origin"][frame][~ignored]
            )
            and np.allclose(
                pixels[mask], data["observed_px"][frame][mask], atol=1e-3, rtol=0
            )
        ):
            raise ValueError(
                f"{frame}번 관절 표식이 기존 계산과 달라 전체 계산이 필요합니다."
            )


def reconcile_existing(job, run, base):
    from dance import observations, save_result, checksum
    from final_observations import fit_final_observations, prepare_observations

    if Path(base).resolve() == (run / "motion.npz").resolve():
        raise ValueError("이전 모형과 별도의 작업 폴더를 사용하세요.")
    pages, direct = observations(job, run)
    with np.load(base) as archive:
        data = dict(archive)
    validate_base(job, pages, direct, data)
    usable_pages, conflicts = prepare_observations(pages)
    fitted = fit_final_observations(data, usable_pages, pages)
    fitted["conflicting_hand_links"] = conflicts
    fitted["base_motion_sha256"] = checksum(base)
    with tempfile.TemporaryDirectory(dir=run) as scratch:
        save_result(job, run, Path(scratch), fitted, pages)
