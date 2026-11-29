"""Bridge an occluded leg only between independently identified observations.

Observations use page['companion_leg_observations']: entries have actor, side,
ankle_xy, and optionally knee_xy. These must be independently identified in the
source; bare pose labels or the other shoe's outline are not such evidence.
The 3-D depth is inferred from the pre-existing pose, not measured by a camera.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp
import anatomy
from limb_fit import solve_limb

CHAINS = ((4, 5, 6), (1, 2, 3))


def _world_from_pixel(data, i, xy, prior):
    origin, axes = data["camera_origin"][i], data["camera_axes"][i]
    scale = data["focal"][i] * data["size"][0]
    uv = (np.asarray(xy, float) - data["size"] / 2) / scale
    depth = (prior - origin) @ axes[:, 1]
    return origin + axes @ np.array([uv[0] * depth, depth, -uv[1] * depth])


def _basis(foot):
    forward = foot[1] - foot[0]
    forward /= max(np.linalg.norm(forward), 1e-12)
    across = foot[3] - foot[2]
    across -= forward * np.dot(forward, across)
    across /= max(np.linalg.norm(across), 1e-12)
    return np.stack((forward, across, np.cross(forward, across)), axis=1)


def bridge_companion(data, body, slot, tracked_side, groups, begin, end, pages):
    """Mutate only bounded gaps with two explicit companion ankle observations.

    Returns changed spans. Samples between endpoints are inferred and are not
    advertised as measured; caller should retain the spans with the output.
    No floor lock, raw hidden joint samples, or tracked shoe observations guide
    the bridge. A shot cut, missing body or no anchors means no change.
    """
    side = 1 - tracked_side
    side_name = ("left", "right")[side]
    hip, knee, ankle = CHAINS[side]
    foot = list(anatomy.FEET[side])
    actor = int(data["actor_ids"][slot])
    anchors = []
    px = float(data["size"][0]) / 1920.0
    for i in range(begin, min(end, len(pages))):
        page = pages[i]
        observations = list(page.get("companion_leg_observations", []))
        # Reviewed per-joint marks also count, but machine and interpolated
        # proposals are never used as independent anchors.
        who = str(actor)
        marks = page.get("actors", {}).get(who, {})
        excluded = (
            set(page.get("machine_proposals", {}).get(who, []))
            | set(page.get("interpolated_landmarks", {}).get(who, []))
            | set(page.get("tracked_and_reviewed", {}).get(who, []))
        )
        if str(ankle) in marks and ankle not in excluded:
            obs = {"actor": actor, "side": side_name, "ankle_xy": marks[str(ankle)][:2]}
            if str(knee) in marks and knee not in excluded:
                obs["knee_xy"] = marks[str(knee)][:2]
            observations.append(obs)
        for obs in observations:
            if int(obs.get("actor", -1)) != actor or obs.get("side") != side_name:
                continue
            xy = np.asarray(obs.get("ankle_xy", []), float)
            if xy.shape != (2,) or not np.isfinite(xy).all():
                continue
            # A point on the tracked shoe cannot establish the other ankle.
            shoe = [points[i]["xy"] for points in groups.values() if i in points]
            if shoe and min(np.linalg.norm(xy - np.asarray(p)) for p in shoe) < 25 * px:
                continue
            # The same shoe's ankle can be well behind its toe. If the
            # candidate agrees with the tracked leg's predicted ankle and is
            # also near its visible shoe, the anatomical assignment is
            # ambiguous; do not promote it to an independent anchor.
            if shoe and "projected_px" in data:
                tracked_xy = data["projected_px"][i, slot, CHAINS[tracked_side][2]]
                if (
                    np.isfinite(tracked_xy).all()
                    and np.linalg.norm(xy - tracked_xy) < 45 * px
                    and min(np.linalg.norm(xy - np.asarray(p)) for p in shoe) < 180 * px
                ):
                    continue
            if not anchors or anchors[-1][0] != i:
                anchors.append((i, obs))
    # Reject a short run of swapped labels only when the surrounding
    # independently observed ankle positions form a compact cluster.
    # Large, sustained steps remain untouched.
    if len(anchors) >= 5:
        accepted = []
        for j, item in enumerate(anchors):
            t, obs = item
            nearby = [
                other
                for k, other in enumerate(anchors)
                if k != j
                and abs(k - j) <= 3
                and abs(other[0] - t) <= max(3, int(float(data.get("fps", 24)) * 0.5))
            ]
            if len(nearby) >= 4:
                points = np.asarray([p["ankle_xy"] for _, p in nearby], float)
                center = np.median(points, axis=0)
                spread = np.median(np.linalg.norm(points - center, axis=1))
                if (
                    spread < 25 * px
                    and np.linalg.norm(np.asarray(obs["ankle_xy"]) - center) > 45 * px
                ):
                    continue
            accepted.append(item)
        anchors = accepted
    # A mislabeled ankle on the other shoe can be far from its toe. Reject
    # isolated image-space identity flips using two neighboring independent
    # anchors; do not reject sustained movement or infer a missing endpoint.
    if len(anchors) >= 3:
        accepted = [anchors[0]]
        for previous, current, following in zip(anchors, anchors[1:], anchors[2:]):
            ta, a = previous
            t, obs = current
            tb, b = following
            if tb - ta > max(3, int(float(data.get("fps", 24)) * 0.75)):
                accepted.append(current)
                continue
            qa, q, qb = (np.asarray(item["ankle_xy"], float) for item in (a, obs, b))
            expected = qa + (qb - qa) * ((t - ta) / (tb - ta))
            if np.linalg.norm(q - expected) <= max(35.0 * px, np.linalg.norm(qb - qa)):
                accepted.append(current)
        accepted.append(anchors[-1])
        anchors = accepted
    spans = []
    if len(anchors) < 2:
        return spans
    source = body[:, slot].copy()
    cuts = np.unique(
        np.r_[
            data.get("cuts", [0]),
            [i for i, page in enumerate(pages) if page.get("cut")],
        ]
    )
    times = np.array([a[0] for a in anchors])
    split = np.searchsorted(cuts, times, side="right")
    active = np.isfinite(source[:, [hip, knee, ankle, *foot]]).all(axis=(1, 2))
    # Do not carry evidence through an absence or a cut.
    split = split + np.cumsum(~active)[times]
    for indices in np.split(np.arange(len(times)), np.flatnonzero(np.diff(split)) + 1):
        if len(indices) < 2:
            continue
        selected = [anchors[j] for j in indices]
        observed = times[indices]
        lo, hi = observed[[0, -1]]
        raw = source[lo : hi + 1].astype(float)
        if not active[lo : hi + 1].all():
            continue
        ts = np.arange(lo, hi + 1)
        end_xyz = []
        bend = []
        for t, o in selected:
            end_xyz.append(_world_from_pixel(data, t, o["ankle_xy"], source[t, ankle]))
            guide = (
                source[t, knee]
                if "knee_xy" not in o
                else _world_from_pixel(data, t, o["knee_xy"], source[t, knee])
            )
            bend.append(guide - source[t, hip])
        target = PchipInterpolator(observed, end_xyz, axis=0)(ts)
        guide = raw[:, hip] + PchipInterpolator(observed, bend, axis=0)(ts)
        offsets = source[lo : hi + 1, foot] - source[lo : hi + 1, ankle, None]
        for (a, _), (b, _) in zip(selected, selected[1:]):
            first = _basis(source[a, foot])
            last = _basis(source[b, foot])
            if np.linalg.det(first) > 0.99 and np.linalg.det(last) > 0.99:
                original = source[a, foot] - source[a, ankle]
                mats = Slerp(
                    [a, b], Rotation.from_matrix(np.stack((np.eye(3), last @ first.T)))
                )(np.arange(a, b + 1)).as_matrix()
                offsets[a - lo : b - lo + 1] = np.einsum("nij,kj->nki", mats, original)
            spans.append((int(a), int(b)))
        contacts = []
        for j, t in enumerate(ts):
            observed = pages[t].get("floor_contacts", {}).get(str(actor), [])
            soles = [joint for joint in foot if joint in observed]
            if soles:
                sole = soles[0]
                target[j, 2] = source[t, sole, 2] - offsets[j, foot.index(sole), 2]
                contacts.append((j, sole))
        solve_limb(raw, (hip, knee, ankle), target, foot, bend=guide)
        raw[:, foot] = raw[:, ankle, None] + offsets
        # An unreachable correction must not lift an explicitly observed contact.
        for j, sole in contacts:
            if abs(raw[j, sole, 2] - source[lo + j, sole, 2]) > 1e-5:
                raw[j, [knee, ankle, *foot]] = source[lo + j, [knee, ankle, *foot]]
        for j in (knee, ankle, *foot):
            body[lo : hi + 1, slot, j] = raw[:, j]
    return spans
