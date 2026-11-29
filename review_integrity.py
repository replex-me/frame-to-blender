"""Track frame-by-frame reviewer findings against the exact fitted artifacts."""

import hashlib
import json
import uuid
from pathlib import Path

import anatomy as A

CHAINS = ("head", "trunk", "left_arm", "right_arm", "left_leg", "right_leg")
STATES = {"visible", "contour", "hidden", "outside", "uncertain"}
RESULTS = {"consistent", "issue", "uncertain", "start", "cut", "entered"}
ARTIFACTS = (
    "motion.npz",
    "motion.blend",
    "comparison.mp4",
    "motion-audit.json",
    "motion-audit.npz",
)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_hash(run):
    digest = hashlib.sha256()
    for path in [run / "job.json", *sorted((run / "pages").glob("*.json"))]:
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(file_hash(path)))
    return digest.hexdigest()


def record_fit(run):
    manifest = {
        "fit_id": uuid.uuid4().hex,
        "inputs_sha256": input_hash(run),
        "artifacts": {name: file_hash(run / name) for name in ARTIFACTS},
    }
    path = run / "fit-manifest.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    temp.replace(path)


def read_pages(run, count):
    pages = []
    for frame in range(count):
        path = run / "pages" / f"{frame:08}.json"
        pages.append(json.loads(path.read_text()) if path.exists() else None)
    return pages


def direct_joint(page, who, joint):
    if page.get("interpolated") or str(joint) not in page["actors"][who]:
        return False
    return not any(
        joint in page.get(field, {}).get(who, [])
        for field in (
            "machine_proposals",
            "tracked_and_reviewed",
            "interpolated_landmarks",
        )
    )


def observation_boundaries(pages):
    """Nearest independent observations, within one shot and continuous presence."""
    previous = [{} for _ in pages]
    following = [{} for _ in pages]
    for direction, output in (
        (range(len(pages)), previous),
        (range(len(pages) - 1, -1, -1), following),
    ):
        nearest = {}
        last_actors = set()
        for frame in direction:
            page = pages[frame]
            if page is None:
                nearest.clear()
                last_actors = set()
                continue
            actors = set(page["actors"])
            if direction.step == 1 and page.get("cut"):
                nearest.clear()
                last_actors = set()
            if (
                direction.step == -1
                and frame + 1 < len(pages)
                and pages[frame + 1] is not None
                and pages[frame + 1].get("cut")
            ):
                nearest.clear()
                last_actors = set()
            for who in last_actors - actors:
                nearest.pop(who, None)
            for who in actors:
                positions = nearest.setdefault(who, [None] * len(A.NAMES))
                output[frame][who] = positions.copy()
                for joint in range(len(A.NAMES)):
                    if direct_joint(page, who, joint):
                        positions[joint] = frame
            last_actors = actors
    return previous, following


def prepare_review(run, frame, pages=None, boundaries=None):
    """Create an uncompleted review form without replacing a reviewer's work."""
    run = Path(run)
    page_path = run / "pages" / f"{frame:08}.json"
    manifest_path = run / "fit-manifest.json"
    if not page_path.is_file() or not manifest_path.is_file():
        return None
    if pages is None:
        count = json.loads((run / "job.json").read_text())["frames"]
        pages = read_pages(run, count)
    if boundaries is None:
        boundaries = observation_boundaries(pages)
    page = pages[frame]
    source = {
        key: page[key]
        for key in (
            "actors",
            "occlusions",
            "floor_contacts",
            "limb_centerlines",
            "limb_contours",
            "visible_limbs",
            "landmark_bounds",
            "toe_outlines",
            "floor_surfaces",
            "machine_proposals",
            "interpolated_landmarks",
            "tracked_and_reviewed",
            "links",
        )
        if key in page
    }
    actors = {
        who: {
            "joints": {str(j): None for j in range(len(A.NAMES))},
            "chains": {
                chain: {"state": None, "basis": "", "note": ""} for chain in CHAINS
            },
            "occlusion_checks": {
                str(j): {"before_frame": "", "after_frame": "", "basis": ""}
                for j in range(len(A.NAMES))
                if str(j) not in page["actors"][who]
            },
            "occlusion_reference": {
                str(j): {
                    "before_frame": boundaries[0][frame][who][j],
                    "after_frame": boundaries[1][frame][who][j],
                }
                for j in range(len(A.NAMES))
                if str(j) not in page["actors"][who]
            },
        }
        for who in page["actors"]
    }
    form = {
        "frame": frame,
        "fit_sha256": file_hash(manifest_path),
        "scene_reviewed": False,
        "playback_reviewed": False,
        "source_observations": source,
        "actors": actors,
    }
    directory = run / "reviews"
    directory.mkdir(exist_ok=True)
    path = directory / f"{frame:08}.json"
    try:
        with path.open("x") as stream:
            json.dump(form, stream, ensure_ascii=False, indent=2)
    except FileExistsError:
        pass
    return path


def audit(run):
    run = Path(run)
    manifest_path = run / "fit-manifest.json"
    if not manifest_path.exists():
        return {"state": "draft", "reason": "계산 결과의 입력과 파일 지문이 없습니다."}
    manifest = json.loads(manifest_path.read_text())
    if manifest["inputs_sha256"] != input_hash(run):
        return {"state": "stale", "reason": "판독 자료가 계산 이후 바뀌었습니다."}
    for name, expected in manifest["artifacts"].items():
        if not (run / name).is_file() or file_hash(run / name) != expected:
            return {
                "state": "stale",
                "reason": f"계산 결과 파일이 바뀌었습니다: {name}",
            }
    fit_hash = file_hash(manifest_path)
    job = json.loads((run / "job.json").read_text())
    if "video" in job and "sha256" in job:
        video = Path(job["video"])
        if not video.is_file() or file_hash(video) != job["sha256"]:
            return {
                "state": "stale",
                "reason": "원본 영상이 없거나 원본 영상의 내용이 바뀌었습니다.",
            }
    missing, invalid, issues = [], [], []
    pages = read_pages(run, job["frames"])
    boundaries = observation_boundaries(pages)
    previous_actors = set()
    for frame in range(job["frames"]):
        page_path = run / "pages" / f"{frame:08}.json"
        review_path = run / "reviews" / f"{frame:08}.json"
        if not page_path.exists() or not review_path.exists():
            missing.append(frame)
            if page_path.exists():
                previous_actors = set(pages[frame]["actors"])
            else:
                previous_actors = set()
            continue
        page = pages[frame]
        try:
            review = json.loads(review_path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            invalid.append(frame)
            previous_actors = set(page["actors"])
            continue
        actors = page["actors"]
        valid = (
            isinstance(review, dict)
            and review.get("frame") == frame
            and review.get("fit_sha256") == fit_hash
            and review.get("scene_reviewed") is True
            and review.get("playback_reviewed") is True
            and isinstance(review.get("actors"), dict)
            and set(review["actors"]) == set(actors)
        )
        if valid:
            for who, marks in actors.items():
                item = review["actors"][who]
                if not isinstance(item, dict):
                    valid = False
                    break
                joints = item.get("joints", {})
                chains = item.get("chains", {})
                if (
                    not isinstance(joints, dict)
                    or not isinstance(chains, dict)
                    or set(joints) != {str(j) for j in range(len(A.NAMES))}
                    or set(chains) != set(CHAINS)
                ):
                    valid = False
                    break
                for joint, state in joints.items():
                    if (
                        not isinstance(state, str)
                        or state not in STATES
                        or (joint in marks and state != marks[joint][2])
                        or (joint not in marks and state in {"visible", "contour"})
                    ):
                        valid = False
                        break
                    if state == "uncertain":
                        issues.append((frame, who, f"joint {joint} uncertain"))
                hidden = [int(j) for j, state in joints.items() if state == "hidden"]
                checks = item.get("occlusion_checks", {})
                if not isinstance(checks, dict):
                    valid = False
                    break
                for joint in hidden:
                    check = checks.get(str(joint))
                    if (
                        not isinstance(check, dict)
                        or "before_frame" not in check
                        or "after_frame" not in check
                        or type(check["before_frame"]) not in (int, type(None))
                        or type(check["after_frame"]) not in (int, type(None))
                        or check["before_frame"] != boundaries[0][frame][who][joint]
                        or check["after_frame"] != boundaries[1][frame][who][joint]
                        or not isinstance(check.get("basis"), str)
                        or not check["basis"].strip()
                    ):
                        valid = False
                        break
                for chain, result in chains.items():
                    if (
                        not isinstance(result, dict)
                        or not isinstance(result.get("state"), str)
                        or result.get("state") not in RESULTS
                        or not isinstance(result.get("basis"), str)
                        or not result["basis"].strip()
                    ):
                        valid = False
                        break
                    state = result["state"]
                    allowed_boundary = (
                        "start"
                        if frame == 0
                        else (
                            "cut"
                            if page.get("cut")
                            else "entered" if who not in previous_actors else None
                        )
                    )
                    if (
                        state in {"start", "cut", "entered"}
                        and state != allowed_boundary
                    ):
                        valid = False
                    if state in {"issue", "uncertain"}:
                        if (
                            not isinstance(result.get("note"), str)
                            or not result["note"].strip()
                        ):
                            valid = False
                        issues.append((frame, who, f"{chain} {state}"))
                if not valid:
                    break
        if not valid:
            invalid.append(frame)
        previous_actors = set(actors)
    return {
        "state": (
            "incomplete" if missing or invalid else "issues" if issues else "reviewed"
        ),
        "frames": job["frames"],
        "missing_frames": missing,
        "invalid_frames": invalid,
        "unresolved": issues,
        "fit_sha256": fit_hash,
    }
