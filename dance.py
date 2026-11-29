"""Local frame review and editable motion reconstruction."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import cv2
import numpy as np

import anatomy as A


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(video, run, stride):
    video = video.resolve()
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate:frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(video),
        ]
    )
    probe = json.loads(raw)
    times = np.array([float(f["best_effort_timestamp_time"]) for f in probe["frames"]])
    fps = Fraction(probe["streams"][0]["avg_frame_rate"])
    if len(times) > 1 and np.max(
        abs(times - times[0] - np.arange(len(times)) / float(fps))
    ) > 0.5 / float(fps):
        raise ValueError(
            "가변 속도 영상입니다. 안내서대로 고정 속도 사본을 만들어 사용하세요."
        )
    cap = cv2.VideoCapture(str(video))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError("영상의 첫 장을 읽을 수 없습니다.")
    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()):
        raise ValueError(
            "새 작업에는 빈 폴더를 지정하세요. 기존 작업은 next로 이어갑니다."
        )
    (run / "pages").mkdir()
    write(
        run / "job.json",
        dict(
            video=str(video),
            sha256=checksum(video),
            fps=str(fps),
            frames=len(times),
            size=list(img.shape[1::-1]),
            stride=stride,
        ),
    )


def needed(job):
    return sorted(set(range(0, job["frames"], job["stride"])) | {job["frames"] - 1})


def next_frames(job, run, count, start, comparison=False, part="full"):
    indices = needed(job) if start is None else range(start, job["frames"])
    selected = [
        i for i in indices if start is not None or not pagefile(run, i).exists()
    ][:count]
    if comparison:
        from review_integrity import observation_boundaries, read_pages

        all_pages = read_pages(run, job["frames"])
        boundaries = observation_boundaries(all_pages)
        with np.load(run / "motion.npz") as fitted:
            detail_data = {key: fitted[key] for key in ("actor_ids", "projected_px")}
        source_cap = cv2.VideoCapture(job["video"])
    cap = cv2.VideoCapture(str(run / "comparison.mp4") if comparison else job["video"])
    cache = run / ("comparisons" if comparison else "views")
    cache.mkdir(exist_ok=True)
    for i in selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, image = cap.read()
        path = cache / f"{i:08}.png"
        if not ok or not cv2.imwrite(str(path), image):
            raise OSError(f"프레임 {i} 추출 실패")
        print(path)
        if comparison:
            from review_integrity import prepare_review

            form = prepare_review(run, i, all_pages, boundaries)
            if form:
                print(form)
            if all_pages[i] is not None:
                from review_visual import make_details

                source_cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                source_ok, source_image = source_cap.read()
                if not source_ok:
                    raise OSError(f"원본 프레임 {i} 추출 실패")
                for detail in make_details(
                    run, i, all_pages[i], detail_data, source_image, part
                ):
                    print(detail)
    cap.release()
    if comparison:
        source_cap.release()
    if comparison and selected:
        # Include neighboring images for the transition into and out of the
        # requested range. The comparison movie has a constant, rational frame rate.
        lo = max(0, selected[0] - 1)
        hi = min(job["frames"], selected[-1] + 2)
        clip = cache / f"{lo:08}-{hi - 1:08}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                f"{float(Fraction(lo) / Fraction(job['fps'])):.9f}",
                "-i",
                str(run / "comparison.mp4"),
                "-frames:v",
                str(hi - lo),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(clip),
            ],
            check=True,
        )
        print(clip)
    if not selected:
        print("예약된 판독 완료. fit을 실행하세요.")


def pagefile(run, i):
    return run / "pages" / f"{i:08}.json"


def validate_shin_observations(row, size, path):
    """Validate a named shoe and its visible shin in source image coordinates."""
    seen = set()
    for line in row.get("shoe_limb_centerlines", ()):
        who, track = line.get("actor"), line.get("track")
        points = np.asarray(line.get("xy"), dtype=float)
        sigma = line.get("sigma_px")
        if not (
            type(who) is int
            and str(who) in row["actors"]
            and isinstance(track, str)
            and track.strip()
            and (who, track) not in seen
            and points.shape == (2, 2)
            and np.all(points >= 0)
            and np.all(points < size)
            and np.any(points[0] != points[1])
            and type(sigma) in (float, int)
            and np.isfinite(sigma)
            and sigma > 0
        ):
            raise ValueError(
                f"구두와 연결한 정강이의 인물·구두 이름·선·판독 오차를 확인하세요: {path}"
            )
        seen.add((who, track))


def observations(job, run):
    pages = {}
    for path in sorted((run / "pages").glob("*.json")):
        row = json.loads(path.read_text())
        i = row["frame"]
        if (
            not isinstance(i, int)
            or not 0 <= i < job["frames"]
            or path != pagefile(run, i)
        ):
            raise ValueError(f"프레임 번호 불일치: {path}")
        for who, marks in row["actors"].items():
            if not who.isdecimal() or str(int(who)) != who:
                raise ValueError(f"잘못된 인물 번호: {path}")
            for joint, (x, y, state) in marks.items():
                w, h = job["size"]
                if not (
                    0 <= int(joint) < len(A.NAMES)
                    and 0 <= x < w
                    and 0 <= y < h
                    and state in ("visible", "contour")
                ):
                    raise ValueError(f"잘못된 관측: {path}, {joint}")
        validate_shin_observations(row, job["size"], path)
        upright = row.get("torso_upright", {})
        if not isinstance(upright, dict) or any(
            who not in row["actors"] or value is not True
            for who, value in upright.items()
        ):
            raise ValueError(f"직립 관측의 인물 또는 값 확인 필요: {path}")
        for link in row.get("links", []):
            if "torso_order" in link:
                pair = link["torso_order"]
                if (
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or any(
                        type(who) is not int or str(who) not in row["actors"]
                        for who in pair
                    )
                    or pair[0] == pair[1]
                ):
                    raise ValueError(f"몸통의 앞뒤 인물 확인 필요: {path}")
        pages[i] = row
    missing = sorted(set(needed(job)) - pages.keys())
    if missing:
        raise ValueError(f"원본 직접 판독 필요: {missing[:12]}")
    direct = sorted(pages)
    for lo, hi in zip(direct, direct[1:]):
        if hi == lo + 1:
            continue
        left, right = pages[lo], pages[hi]
        if (
            right.get("cut")
            or set(left["actors"]) != set(right["actors"])
            or any(
                left.get(k) != right.get(k)
                for k in ("floor_contacts", "links", "torso_upright")
            )
        ):
            raise ValueError(f"전환 또는 접촉 변화: {lo + 1}~{hi - 1} 직접 판독 필요")
        for i in range(lo + 1, hi):
            t = (i - lo) / (hi - lo)
            actors = {}
            for who, a in left["actors"].items():
                b = right["actors"][who]
                actors[who] = {
                    j: [
                        *((1 - t) * np.array(a[j][:2]) + t * np.array(b[j][:2])),
                        "contour",
                    ]
                    for j in a.keys() & b.keys()
                }
            pages[i] = dict(frame=i, actors=actors, interpolated=True)
            for field in (
                "facing",
                "head_facing",
                "floor_contacts",
                "links",
                "torso_upright",
            ):
                if field in left and left[field] == right.get(field):
                    pages[i][field] = left[field]
    return [pages[i] for i in range(job["frames"])], direct


def seed(job, pages, ids, cuts, output):
    # Relative monocular initialization. Apparent torso length sets depth when available.
    n, k = len(pages), len(ids)
    w, h = job["size"]
    origin = np.array([0.0, 0.0, 1.0])
    xyz = np.full((n, k, len(A.NAMES), 3), np.nan, np.float32)
    for i, row in enumerate(pages):
        for who, marks in row["actors"].items():
            a = int(who)
            previous = i > 0 and i not in cuts and np.isfinite(xyz[i - 1, a, 0]).all()
            depth = xyz[i - 1, a, 0, 1] if previous else 3.0
            if "0" in marks and "9" in marks:
                torso = np.linalg.norm(np.subtract(marks["0"][:2], marks["9"][:2]))
                if torso > 1:
                    depth = np.clip(w * A.REST[9, 2] / torso, 0.5, 100)
            anchors = [int(j) for j in marks]
            if anchors:
                uv = np.array([marks[str(j)][:2] for j in anchors])
                offsets = (uv - [w / 2, h / 2]) * [1, -1] * depth / w - A.REST[anchors][
                    :, [0, 2]
                ]
                x, z = np.median(offsets, axis=0)
                root = origin + [x, depth, z]
            else:
                root = xyz[i - 1, a, 0] if previous else origin + [0, depth, 0]
            xyz[i, a] = A.REST + root
    np.savez(
        output,
        xyz=xyz,
        span=np.where(np.isfinite(xyz[:, :, 0, 0]), 0, -1),
        camera_axes=np.tile(np.eye(3), (n, 1, 1)),
        camera_origin=np.tile(origin, (n, 1)),
        focal=np.ones(n),
        size=[w, h],
        cuts=cuts,
        fps=float(Fraction(job["fps"])),
        actor_names=[f"Dancer {a + 1}" for a in ids],
    )


def preview(job, data, output):
    from skin_render import draw

    w, h = job["size"]
    cap = cv2.VideoCapture(job["video"])
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{2 * h}",
        "-r",
        job["fps"],
        "-i",
        "-",
        "-i",
        job["video"],
        "-map",
        "0:v",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-vf",
        "pad=ceil(iw/2)*2:ih",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(output),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i, pose in enumerate(data["xyz"]):
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"원본 프레임 {i} 누락")
                view = np.full_like(frame, 24)
                draw(
                    view,
                    pose,
                    None,
                    1,
                    camera=(
                        data["camera_origin"][i],
                        data["camera_axes"][i],
                        data["focal"][i] * w,
                    ),
                )
                proc.stdin.write(np.vstack((frame, view)).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("비교 영상 인코딩 실패")
    finally:
        cap.release()


def fit(job, run):
    from direct_frame_pose import build
    from refine_direct_depth import refine
    from trajectories import reconcile
    from screenfit import refine_pixels
    from source_flow import image_motion
    from articulated_tracks import fit_articulated_tracks
    from leg_continuity import reconcile_legs
    from lower_body import correct_lower_body

    pages, direct = observations(job, run)
    from final_observations import prepare_observations

    source_pages = pages
    pages, conflicts = prepare_observations(source_pages)
    ids = sorted({int(who) for row in pages for who in row["actors"]})
    if not ids or ids != list(range(len(ids))):
        raise ValueError(
            "무용수 번호는 0부터 연속으로 부여하세요. 적어도 한 사람이 필요합니다."
        )
    cuts = sorted({0} | {row["frame"] for row in pages if row.get("cut")})
    notes = dict(pages=pages, size=job["size"], source=job["sha256"], cuts=cuts)
    with tempfile.TemporaryDirectory(dir=run) as scratch:
        tmp = Path(scratch)
        write(tmp / "pages.json", notes)
        seed(job, pages, ids, cuts, tmp / "seed.npz")
        build(
            tmp / "seed.npz", tmp / "pages.json", tmp / "first.npz", video=job["video"]
        )
        with np.load(tmp / "first.npz") as initial:
            data = refine_pixels(refine(notes, reconcile(dict(initial), pages)), pages)
        data = correct_lower_body(data, pages)
        sampled = np.isin(np.arange(len(pages)), direct)
        data["direct_frame"] = sampled
        data["status"][~sampled] = 0
        data["observed_px"][~sampled] = np.nan
        # 0 = unavailable, 1 = independently marked, 2 = image-tracked,
        # 3 = detector proposal, 4 = interpolated. Status records visibility.
        origin = np.where(data["status"] > 0, 1, 0).astype(np.uint8)
        for i, page in enumerate(pages):
            for field, value in (
                ("machine_proposals", 3),
                ("tracked_and_reviewed", 2),
                ("interpolated_landmarks", 4),
            ):
                for who, joints in page.get(field, {}).items():
                    a = int(who)
                    keep = [j for j in joints if data["status"][i, a, j]]
                    origin[i, a, keep] = value
        data["landmark_origin"] = origin
        data["source_flow_px"] = image_motion(job["video"], data)
        data = fit_articulated_tracks(data, pages)
        data = reconcile_legs(data, pages)
        from shoe_tracks import fit_shoe_tracks, trace_shoes

        data = fit_shoe_tracks(data, trace_shoes(job["video"], pages), pages)
        from final_observations import fit_final_observations

        data = fit_final_observations(data, pages, source_pages)
        data["conflicting_hand_links"] = conflicts
        save_result(job, run, tmp, data, source_pages)


def save_result(job, run, tmp, data, pages):
    from motion_audit import save_audit
    from export_blender import build as export

    save_audit(tmp, data, pages)
    np.savez_compressed(tmp / "motion.npz", **data)
    export(tmp / "motion.npz", tmp / "motion.blend")
    preview(job, data, tmp / "comparison.mp4")
    for name in (
        "motion.npz",
        "comparison.mp4",
        "motion.blend",
        "motion-audit.json",
        "motion-audit.npz",
    ):
        (tmp / name).replace(run / name)
    from review_integrity import record_fit

    record_fit(run)
    print("계산 초안 생성. 전 프레임 대조 후 audit으로 검수 상태를 확인하세요.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    init = sub.add_parser("init")
    init.add_argument("video", type=Path)
    init.add_argument("--stride", type=int, choices=(1, 2), default=1)
    nxt = sub.add_parser("next")
    nxt.add_argument("--count", type=int, default=4)
    nxt.add_argument("--from-frame", type=int)
    review = sub.add_parser("review")
    review.add_argument("--from-frame", type=int, required=True)
    review.add_argument("--count", type=int, default=4)
    from review_visual import PARTS

    review.add_argument("--part", choices=PARTS, default="full")
    solve = sub.add_parser("fit")
    resume = sub.add_parser(
        "reconcile", help="기존 모형의 카메라와 뼈대를 유지해 전신 관측을 다시 적용"
    )
    resume.add_argument("--base-motion", type=Path, required=True)
    audit = sub.add_parser(
        "audit", help="현재 산출물에 대한 판독과 동작 대조 상태 확인"
    )
    audit.add_argument(
        "--require-reviewed",
        action="store_true",
        help="검수가 완료되지 않으면 오류로 종료",
    )
    for p in (init, nxt, solve, resume, review, audit):
        p.add_argument("--run", type=Path, default=Path("runs/current"))
    sub.add_parser("joints")
    args = parser.parse_args()
    if args.cmd == "joints":
        for i, name in enumerate(A.NAMES):
            print(i, name)
    elif args.cmd == "init":
        prepare(args.video, args.run, args.stride)
    else:
        job = json.loads((args.run / "job.json").read_text())
        if args.cmd in ("next", "review"):
            if args.count < 1 or (
                args.from_frame is not None and not 0 <= args.from_frame < job["frames"]
            ):
                parser.error("요청한 프레임 범위를 확인하세요.")
            next_frames(
                job,
                args.run,
                args.count,
                args.from_frame,
                args.cmd == "review",
                args.part if args.cmd == "review" else "full",
            )
        elif args.cmd == "audit":
            from review_integrity import audit

            report = audit(args.run)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            if args.require_reviewed and report["state"] != "reviewed":
                raise SystemExit(1)
        else:
            if checksum(Path(job["video"])) != job["sha256"]:
                raise ValueError("처음 판독한 원본과 영상 내용이 다릅니다.")
            if args.cmd == "reconcile":
                from resume_posture import reconcile_existing

                reconcile_existing(job, args.run, args.base_motion)
            else:
                fit(job, args.run)


if __name__ == "__main__":
    main()
