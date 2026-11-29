"""Keep a visible shoe attached to one dancer's leg throughout an annotated track."""

from collections import defaultdict
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

import anatomy
from limb_fit import solve_limb, unit
from screenfit import project

CHAINS = ((4, 5, 6), (1, 2, 3))


def follow(images, xy):
    """Stop at the first patch that does not track back to the original location."""
    path = np.full((len(images), 2), np.nan)
    path[0] = xy
    for i, (a, b) in enumerate(zip(images, images[1:])):
        seed = np.asarray([path[i]], np.float32)
        move, ok, err = cv2.calcOpticalFlowPyrLK(
            a, b, seed, None, winSize=(21, 21), maxLevel=2
        )
        back, valid, _ = cv2.calcOpticalFlowPyrLK(
            b, a, move, None, winSize=(21, 21), maxLevel=2
        )
        if (
            not (ok[0, 0] and valid[0, 0])
            or np.linalg.norm(back - seed) > 1.5
            or err[0, 0] > 22
        ):
            break
        path[i + 1] = move[0]
    return path


def trace_shoes(video, pages):
    """Track only between supplied observations in the same shot and presence span."""
    groups = defaultdict(dict)
    segment = defaultdict(int)
    active = set()
    for i, page in enumerate(pages):
        actors = set(map(int, page["actors"]))
        for actor in actors:
            if i == 0 or page.get("cut") or actor not in active:
                segment[actor] = i
        for item in page.get("shoe_tracks", []):
            actor = item["actor"]
            if actor not in actors or item["feature"] not in ("tip", "ball", "heel"):
                raise ValueError("구두 관측의 인물이나 관측 부위를 확인하세요.")
            xy = np.asarray(item["xy"], float)
            if xy.shape != (2,) or not np.isfinite(xy).all():
                raise ValueError("구두 윤곽점은 유한한 원본 화소 좌표여야 합니다.")
            key = (actor, segment[actor], str(item["track"]), item["feature"])
            if i in groups[key]:
                raise ValueError("같은 장의 구두 특징점이 두 번 기록됐습니다.")
            groups[key][i] = dict(item, xy=xy, method="direct")
        active = actors
    if not groups:
        return {}
    cap = cv2.VideoCapture(str(video))
    try:
        for points in groups.values():
            samples = sorted(points)
            for lo, hi in zip(samples, samples[1:]):
                if hi == lo + 1:
                    continue
                start, end = points[lo], points[hi]
                # A free-moving shoe may rise or turn between unlike contact states.
                # Coordinates can track through the transition, but do not carry a floor lock.
                a, b = start["xy"], end["xy"]
                size = np.array([cap.get(3), cap.get(4)])
                pad = max(35.0, np.linalg.norm(b - a) * 0.25)
                left, top = np.maximum(0, np.floor(np.minimum(a, b) - pad)).astype(int)
                right, bottom = np.minimum(
                    size, np.ceil(np.maximum(a, b) + pad + 1)
                ).astype(int)
                if right - left < 8 or bottom - top < 8:
                    continue
                images = []
                cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
                for i in range(lo, hi + 1):
                    ok, frame = cap.read()
                    if not ok:
                        raise OSError(f"구두 추적 원본 {i}번 읽기 실패")
                    images.append(
                        cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
                    )
                offset = np.array([left, top])
                forward = follow(images, a - offset) + offset
                backward = follow(images[::-1], b - offset)[::-1] + offset
                for j in range(1, hi - lo):
                    if not np.isfinite([forward[j], backward[j]]).all():
                        continue
                    if np.linalg.norm(forward[j] - backward[j]) > start.get(
                        "sigma_px", 6
                    ):
                        continue
                    t = j / (hi - lo)
                    point = dict(
                        start, xy=(1 - t) * forward[j] + t * backward[j], method="image"
                    )
                    if start.get("direction") != end.get("direction"):
                        point.pop("direction", None)
                    if start["state"] != end["state"]:
                        point["state"] = "outline"
                    points[lo + j] = point
    finally:
        cap.release()
    return groups


def feature_position(foot, name):
    if name == "tip":
        return (foot[..., 2, :] + foot[..., 3, :]) / 2
    return foot[..., 0 if name == "heel" else 1, :]


def assign(groups, data, slot):
    scores = np.zeros(2)
    declared = set()
    for feature, points in groups.items():
        for i, item in points.items():
            if item.get("side"):
                declared.add(item["side"])
            if item["method"] != "direct":
                continue
            for side, foot in enumerate(anatomy.FEET):
                model = feature_position(
                    data["projected_px"][i, slot, list(foot)], feature
                )
                scores[side] += np.linalg.norm(model - item["xy"])
    if len(declared) > 1:
        raise ValueError("같은 구두 추적의 좌우 판독이 충돌합니다.")
    if declared:
        which = next(iter(declared))
        return {"left": 0, "right": 1}[which], scores
    return int(np.argmin(scores)), scores


def correct_track(data, body, slot, side, groups, begin, end, requests=None):
    fps = float(data["fps"])
    hip, knee, ankle = CHAINS[side]
    foot = list(anatomy.FEET[side])
    raw = body[begin:end, slot].astype(float)
    n = len(raw)
    valid = np.isfinite(raw[:, [hip, knee, ankle, *foot]]).all(axis=(1, 2))
    # Never blend across a missing dancer, a cut, or a nonpositive view depth.
    if not valid.all():
        return
    cam = data["camera_origin"][begin:end]
    axes = data["camera_axes"][begin:end]
    scale = data["focal"][begin:end] * data["size"][0]
    shoe = raw[:, foot]
    forward = unit(shoe[:, 1] - shoe[:, 0])
    normal = unit(np.cross(forward, shoe[:, 3] - shoe[:, 2]))
    normal *= np.where(
        np.sum(normal * (raw[:, ankle] - shoe[:, 0]), axis=1) < 0, -1, 1
    )[:, None]
    local_basis = np.stack((forward, np.cross(normal, forward), normal), axis=-1)
    floor_forward = unit(np.column_stack((forward[:, :2], np.zeros(n))))
    planar = axes[:, :, 0].copy()
    planar[:, 2] = 0
    planar = unit(planar)
    # An observed direction is a half-plane constraint, not a measured 3D yaw.
    # Only turn a flipped estimate when the source supplied an outline direction.
    direction = np.zeros(n)
    state = np.full(n, "", dtype=object)
    for feature, points in groups.items():
        for i, item in points.items():
            if begin <= i < end:
                j = i - begin
                if item.get("direction"):
                    direction[j] = np.sign(item["direction"][0])
                if item["state"] == "floor" or not state[j]:
                    state[j] = item["state"]
    reverse = np.sum(floor_forward * planar, axis=1) * direction < 0
    floor_forward[reverse] *= -1
    # Average shoe orientation only within visibly grounded runs. A lift and
    # a genuine pivot remain separate from a flat support interval.
    target_shoe = shoe.copy()
    target_offset = raw[:, ankle].copy()
    for a, b in np.flatnonzero(np.diff(np.r_[False, state == "floor", False])).reshape(
        -1, 2
    ):
        fwd = unit(
            gaussian_filter1d(
                floor_forward[a:b], max(0.5, fps * 0.14), axis=0, mode="nearest"
            )
        )
        up = np.broadcast_to([0.0, 0.0, 1.0], fwd.shape)
        dest = np.stack((fwd, np.cross(up, fwd), up), axis=-1)
        rot = local_basis[a:b] @ dest.transpose(0, 2, 1)
        pivot = shoe[a:b, 0]
        target_shoe[a:b] = pivot[:, None] + (shoe[a:b] - pivot[:, None]) @ rot
        target_offset[a:b] = pivot + np.einsum(
            "ni,nij->nj", raw[a:b, ankle] - pivot, rot
        )
    desired = target_offset.copy()
    marked = np.zeros(n, bool)
    for j in range(n):
        i = begin + j
        terms = []
        for feature, points in groups.items():
            if i not in points:
                continue
            item = points[i]
            q = feature_position(target_shoe[j], feature)
            uv = (item["xy"] - data["size"] / 2) / scale[j]
            ray = unit(axes[j] @ np.array([uv[0], 1.0, -uv[1]]))
            # Intersect the image ray with the stage. Keep the target reachable
            # without stretching the leg or pulling the dancer's partner.
            delta = target_offset[j] - q
            rel = cam[j] + delta - raw[j, hip]
            reach = np.linalg.norm(raw[j, knee] - raw[j, hip]) + np.linalg.norm(
                raw[j, ankle] - raw[j, knee]
            )
            along = -rel @ ray
            span = np.sqrt(max(0.0, reach**2 - np.linalg.norm(rel + along * ray) ** 2))
            if requests is not None:
                if state[j] == "floor" and ray[2] < -1e-4:
                    target = cam[j] - (cam[j, 2] / ray[2]) * ray + delta
                    requests.setdefault((i, slot, side), []).append(target)
                continue
            current = (q - cam[j]) @ ray
            depth = (
                -cam[j, 2] / ray[2]
                if state[j] == "floor" and ray[2] < -1e-4
                else current
            )
            distance = np.clip(depth, along - span, along + span)
            terms.append(cam[j] + distance * ray + delta)
        if terms:
            desired[j] = np.mean(terms, axis=0)
            marked[j] = True
    if not marked.any():
        return
    # Missing image tracks remain inference. Interpolate only a correction
    # between observed anchors, fade its ends without changing a distant pose.
    ids = np.flatnonzero(marked)
    shift = desired - target_offset
    decay = max(1.0, fps * 0.18)
    nearby = np.minimum(np.abs(np.arange(n) - ids[0]), np.abs(np.arange(n) - ids[-1]))
    influence = np.ones(n)
    outside = (np.arange(n) < ids[0]) | (np.arange(n) > ids[-1])
    influence[outside] = np.clip(1 - nearby[outside] / decay, 0, 1)
    for c in range(3):
        shift[:, c] = np.interp(np.arange(n), ids, shift[ids, c])
    # A failed patch track inside a long gap must not steer a whole hidden step.
    left = np.maximum.accumulate(np.where(marked, np.arange(n), -n))
    right = np.minimum.accumulate(np.where(marked, np.arange(n), 2 * n)[::-1])[::-1]
    gap = ~marked & ~outside
    influence[gap] = np.clip(
        1 - np.minimum(np.arange(n) - left, right - np.arange(n))[gap] / decay, 0, 1
    )
    dest = raw[:, ankle] + (target_offset + shift - raw[:, ankle]) * influence[:, None]
    guide = raw[:, hip] + gaussian_filter1d(
        raw[:, knee] - raw[:, hip], max(0.5, fps * 0.12), axis=0, mode="nearest"
    )
    pose = raw.copy()
    solve_limb(pose, (hip, knee, ankle), dest, foot, bend=guide)
    pose[:, foot] = pose[:, ankle, None] + target_shoe - target_offset[:, None]
    use = influence > 0
    for joint in [knee, ankle, *foot]:
        body[begin:end, slot, joint][use] = pose[use, joint]


def reach_offset(vector, radius, view):
    """Smallest translation in a metric where camera depth is less certain."""
    length = np.linalg.norm(vector)
    if length <= radius:
        return np.zeros(3)
    depth = view * (vector @ view)
    lateral = vector - depth
    # Twenty-five times the variance in the viewing direction as across it.
    lo, hi = 0.0, max(1.0, length / radius)
    for _ in range(24):
        mid = (lo + hi) * 0.5
        delta = lateral / (1 + mid) + depth / (1 + 25 * mid)
        if np.linalg.norm(delta) > radius:
            lo = mid
        else:
            hi = mid
    return lateral / (1 + hi) + depth / (1 + 25 * hi) - vector


def support_roots(data, body, pages, requests):
    """Reconcile measured sole and leg reach without changing the filmed viewpoint."""
    n, people = body.shape[:2]
    base = body.copy()
    shifts = np.zeros((n, people, 3))
    contacts = defaultdict(list)
    for (i, slot, side), targets in requests.items():
        contacts[i].append((slot, side, np.mean(targets, axis=0)))
    for lo, hi in zip(data["cuts"], np.r_[data["cuts"][1:], n]):
        # A pair in contact must keep the same translation. Connect only the
        # actors taking part, leaving unrelated performers independent.
        parent = list(range(people))

        def group(a):
            while parent[a] != a:
                a = parent[a]
            return a

        actor_slots = {int(a): i for i, a in enumerate(data["actor_ids"])}
        for page in pages[lo:hi]:
            for link in page.get("links", ()):
                for kind in ("hands", "surface", "limb_contact"):
                    pair = link.get(kind)
                    if pair:
                        a, b = (actor_slots[t[0]] for t in pair)
                        parent[group(a)] = group(b)
        for component in {group(a) for a in range(people)}:
            members = [a for a in range(people) if group(a) == component]
            estimates = np.zeros((hi - lo, 3))
            known = np.zeros(hi - lo, bool)
            for i in range(lo, hi):
                observed = [r for r in contacts.get(i, ()) if r[0] in members]
                if not observed:
                    continue
                known[i - lo] = True
                delta = np.zeros(3)
                for _ in range(3):
                    for a, side, target in observed:
                        hip, knee, ankle = CHAINS[side]
                        points = base[i, a, [hip, knee, ankle]]
                        limit = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
                        view = unit(points[0] - data["camera_origin"][i])
                        delta += reach_offset(
                            points[0] + delta - target, limit - 0.0002, view
                        )
                estimates[i - lo] = delta
            if not known.any():
                continue
            # Anticipate approaching support. Never extrapolate a calibration
            # change across a cut or carry it past the observed interval.
            t = np.arange(hi - lo)
            ids = t[known]
            span = max(1.0, float(data["fps"]) * 0.24)
            nearest = np.minimum(
                t - np.maximum.accumulate(np.where(known, t, -n)),
                np.minimum.accumulate(np.where(known, t, n)[::-1])[::-1] - t,
            )
            for k in range(3):
                estimates[:, k] = np.interp(t, ids, estimates[known, k]) * np.clip(
                    1 - nearest / span, 0, 1
                )
            smoothed = gaussian_filter1d(
                estimates, max(0.5, span / 3), axis=0, mode="nearest"
            )
            for a in members:
                shifts[lo:hi, a] = smoothed
    body += shifts[:, :, None]
    # Existing contact on a different limb still belongs to the same stage.
    for a, actor in enumerate(data["actor_ids"]):
        for side, chain in enumerate(CHAINS):
            ends = list(anatomy.FEET[side])
            tip = chain[2]
            active = np.linalg.norm(shifts[:, a], axis=1) > 1e-7
            confirmed = np.array(
                [
                    bool(
                        set(row.get("floor_contacts", {}).get(str(actor), ()))
                        & set(ends)
                    )
                    for row in pages
                ]
            )
            below = (
                np.min(body[:, a, ends, 2], axis=1)
                < np.minimum(0, np.min(base[:, a, ends, 2], axis=1)) - 0.0001
            )
            ids = np.flatnonzero(
                active & (confirmed | below) & np.isfinite(body[:, a, tip]).all(axis=1)
            )
            if len(ids):
                pose = body[ids, a].copy()
                dest = pose[:, tip].copy()
                dest[:, 2] += np.maximum(
                    0,
                    np.minimum(0, np.min(base[ids, a][:, ends, 2], axis=1))
                    - np.min(pose[:, ends, 2], axis=1),
                )
                dest[confirmed[ids]] = base[ids[confirmed[ids]], a, tip]
                solve_limb(pose, chain, dest, ends)
                body[ids, a] = pose
    return shifts


def fit_shoe_tracks(data, tracks, pages=None):
    if not tracks:
        return data
    body = data["xyz"].copy()
    if pages is None:
        pages = [{} for _ in body]
    by_track = defaultdict(dict)
    for (actor, shot, name, feature), points in tracks.items():
        by_track[actor, shot, name][feature] = points
    labels = {}
    limits = np.r_[data["cuts"], len(body)]
    observed = {}
    costs = {}
    for key, groups in by_track.items():
        actor, shot, _ = key
        slot = list(data["actor_ids"]).index(actor)
        declared, scores = assign(groups, data, slot)
        fixed = any(
            v.get("side") for points in groups.values() for v in points.values()
        )
        if fixed:
            scores[1 - declared] = np.inf
        costs[key] = scores
        observed[key] = set.union(*(set(p) for p in groups.values()))
    # Simultaneously visible distinct shoes must have opposite assignments.
    adjacency = defaultdict(set)
    keys = list(by_track)
    for j, key in enumerate(keys):
        for other in keys[j + 1 :]:
            if key[:2] == other[:2] and observed[key] & observed[other]:
                adjacency[key].add(other)
                adjacency[other].add(key)
    for key in keys:
        if key in labels:
            continue
        coloring = {key: 0}
        queue = [key]
        while queue:
            node = queue.pop()
            for other in adjacency[node]:
                opposite = 1 - coloring[node]
                if other not in coloring:
                    coloring[other] = opposite
                    queue.append(other)
                elif coloring[other] != opposite:
                    raise ValueError(
                        "겹친 구두 추적들의 인물 또는 구간을 다시 확인하세요."
                    )
        scores = [
            sum(costs[node][side ^ flip] for node, side in coloring.items())
            for flip in (0, 1)
        ]
        if not np.isfinite(scores).any():
            raise ValueError("동시에 보이는 두 구두의 좌우 판독이 충돌합니다.")
        flip = int(np.argmin(scores))
        labels.update({node: side ^ flip for node, side in coloring.items()})
    jobs = []
    for key, groups in by_track.items():
        actor, shot, name = key
        ids = sorted(observed[key])
        margin = int(np.ceil(float(data["fps"]) * 0.18))
        start = max(shot, ids[0] - margin)
        stop = min(next(c for c in limits if c > shot), ids[-1] + margin + 1)
        jobs.append(
            (list(data["actor_ids"]).index(actor), labels[key], groups, start, stop)
        )
    requests = {}
    for args in jobs:
        correct_track(data, body, *args, requests=requests)
    shifts = support_roots(data, body, pages, requests)
    from companion_leg import bridge_companion

    inferred = np.zeros(body.shape[:2] + (2,), bool)
    for a, side, groups, start, stop in jobs:
        # Another independently tracked shoe takes priority over an inferred
        # companion. Include its fade margins because correction acts there too.
        allowed = np.ones(stop - start, dtype=bool)
        for other_actor, other_side, _, other_start, other_stop in jobs:
            if other_actor == a and other_side != side:
                lo, hi = max(start, other_start), min(stop, other_stop)
                if lo < hi:
                    allowed[lo - start : hi - start] = False
        edges = np.flatnonzero(np.diff(np.r_[False, allowed, False])).reshape(-1, 2)
        for left, right in edges:
            for lo, hi in bridge_companion(
                data, body, a, side, groups, start + left, start + right, pages
            ):
                inferred[lo + 1 : hi, a, 1 - side] = True
    for args in jobs:
        correct_track(data, body, *args)
    targets = np.full(body.shape[:2] + (2, 3, 2), np.nan, dtype=np.float32)
    methods = np.zeros(targets.shape[:-1], dtype=np.uint8)
    for a, side, groups, start, stop in jobs:
        for feature, points in groups.items():
            j = ("heel", "ball", "tip").index(feature)
            for i, item in points.items():
                targets[i, a, side, j] = item["xy"]
                methods[i, a, side, j] = 1 if item["method"] == "direct" else 2
    projected, _ = project(data, body)
    result = dict(
        data,
        xyz=body,
        projected_px=projected.astype("f4"),
        shoe_stage_shift=shifts.astype("f4"),
        shoe_track_px=targets,
        shoe_track_origin=methods,
        companion_inferred=inferred,
    )
    from leg_sequence import fit_leg_sequences

    from support_sequence import correct_support_sequence, pin_grounded_sequence

    result = correct_support_sequence(result, tracks, pages, labels)
    result = fit_leg_sequences(result, tracks, pages, labels)
    result = pin_grounded_sequence(result, tracks, pages, labels)
    from shoe_association import record_track_assignments

    return record_track_assignments(result, tracks, pages, labels)
