"""Compare shoe-track identity with independent limb and foot observations."""

from collections import defaultdict

import numpy as np

import anatomy


CHAINS = ((4, 5, 6), (1, 2, 3))


def _direct_landmark(page, actor, joint):
    who = str(actor)
    excluded = set(page.get("machine_proposals", {}).get(who, ()))
    excluded.update(page.get("interpolated_landmarks", {}).get(who, ()))
    mark = page.get("actors", {}).get(who, {}).get(str(joint))
    if joint in excluded or not mark or len(mark) < 3:
        return None
    if mark[2] not in ("visible", "contour"):
        return None
    point = np.asarray(mark[:2], dtype=float)
    return point if point.shape == (2,) and np.isfinite(point).all() else None


def review_shoe_associations(pages, tracks):
    """Return source-observation conflicts without changing a shoe's identity.

    Only direct shoe heel/tip pairs define a scale, and only explicit actor
    landmarks or centerlines supply anatomical side evidence. A marker near a
    shoe may belong to either leg during overlap, so conflicting evidence is
    exposed for source review instead of silently selecting a side.
    """
    grouped = defaultdict(dict)
    for (actor, shot, name, feature), points in tracks.items():
        grouped[(actor, shot, name)][feature] = points

    result = {}
    for key, features in grouped.items():
        actor = key[0]
        heels = features.get("heel", {})
        tips = features.get("tip", {})
        evidence = []
        for frame in sorted(heels.keys() & tips.keys()):
            heel, tip = heels[frame], tips[frame]
            if heel.get("method") != "direct" or tip.get("method") != "direct":
                continue
            heel_xy = np.asarray(heel["xy"], dtype=float)
            tip_xy = np.asarray(tip["xy"], dtype=float)
            length = np.linalg.norm(tip_xy - heel_xy)
            if not np.isfinite(length) or length < 12:
                continue
            page = pages[frame]
            for side, foot in enumerate(anatomy.FEET):
                mark = _direct_landmark(page, actor, foot[0])
                if mark is not None and np.linalg.norm(mark - heel_xy) <= 0.4 * length:
                    evidence.append({"frame": frame, "side": side, "kind": "heel"})
            lines = page.get("limb_centerlines", {}).get(str(actor), ())
            for line in lines:
                joints = tuple(line.get("joints", ()))
                for side, chain in enumerate(CHAINS):
                    if joints != chain[1:]:
                        continue
                    points = np.asarray(line.get("xy"), dtype=float)
                    if points.shape != (2, 2) or not np.isfinite(points).all():
                        continue
                    distal = np.linalg.norm(points[1] - heel_xy)
                    proximal = np.linalg.norm(points[0] - heel_xy)
                    if distal <= 0.8 * length and distal < proximal:
                        evidence.append({"frame": frame, "side": side, "kind": "shin"})
        sides = sorted({item["side"] for item in evidence})
        result[key] = {
            "evidence": evidence,
            "observed_sides": sides,
            "conflict": len(sides) > 1,
            "resolved_side": sides[0] if len(sides) == 1 else None,
        }
    return result


def record_track_assignments(data, tracks, pages, labels=None):
    """Attach track identity and anatomical-side evidence to each stored target.

    Status 1 is a model-selected side, 2 is supported by source observations,
    and 3 means the source observations conflict. Only status 2 can be used as
    a confirmed connection between a shoe and a leg. Historical archives can
    recover a model-selected side only when direct source coordinates match
    exactly one side of their stored shoe targets.
    """
    shape = data["xyz"].shape[:2] + (2,)
    names = np.full(shape, "", dtype="U128")
    statuses = np.zeros(shape, dtype=np.uint8)
    assessments = review_shoe_associations(pages, tracks)
    grouped = defaultdict(dict)
    for (actor, shot, name, feature), points in tracks.items():
        grouped[(actor, shot, name)][feature] = points
    actor_slots = {int(actor): i for i, actor in enumerate(data["actor_ids"])}
    targets = data.get("shoe_track_px")
    origins = data.get("shoe_track_origin")
    for key, features in grouped.items():
        actor, _, name = key
        if len(name) > 128:
            raise ValueError("구두 추적 이름이 너무 깁니다.")
        slot = actor_slots[actor]
        assessment = assessments[key]
        if labels is not None:
            side = labels[key]
        elif targets is not None and origins is not None:
            candidates = set()
            for feature, points in features.items():
                feature_index = ("heel", "ball", "tip").index(feature)
                for frame, item in points.items():
                    if item.get("method") != "direct":
                        continue
                    xy = np.asarray(item["xy"], dtype=float)
                    for which in (0, 1):
                        saved = targets[frame, slot, which, feature_index]
                        if (
                            origins[frame, slot, which, feature_index] == 1
                            and np.isfinite(saved).all()
                            and np.allclose(saved, xy, rtol=0, atol=1e-3)
                        ):
                            candidates.add(which)
            side = next(iter(candidates)) if len(candidates) == 1 else None
        else:
            side = None
        if side is None:
            continue
        if assessment["conflict"]:
            status = 3
        elif assessment["resolved_side"] is None:
            status = 1
        elif assessment["resolved_side"] != side:
            status = 3
        else:
            status = 2
        frames = set().union(*(set(points) for points in features.values()))
        lo, hi = min(frames), max(frames)
        for frame in range(lo, hi + 1):
            for line in pages[frame].get("shoe_limb_centerlines", ()):
                if line.get("actor") == actor and line.get("track") == name:
                    frames.add(frame)
        for frame in frames:
            if names[frame, slot, side] and names[frame, slot, side] != name:
                names[frame, slot, side] = ""
                statuses[frame, slot, side] = 3
                continue
            names[frame, slot, side] = name
            statuses[frame, slot, side] = status
    return dict(data, shoe_track_name=names, shoe_track_assignment_status=statuses)
