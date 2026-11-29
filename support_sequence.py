"""Make confirmed grounded shoe observations reachable before leg fitting.

The 2-D shoe ray and ground height fix a tentative 3-D target under the chosen
camera and shoe orientation. Camera calibration, foot yaw, and all unobserved
pose/depth remain estimates; root changes are returned for inspection.
"""

from collections import defaultdict
import numpy as np
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d
from leg_sequence import shoe_offsets, group_tracks
from anatomy import FEET
from limb_fit import solve_limb

CHAINS = ((4, 5, 6), (1, 2, 3))


def _contacts(data, body, groups, headings):
    n = len(body)
    fps = float(data["fps"])
    req = defaultdict(list)
    cuts = np.unique(np.r_[data["cuts"], n]).astype(int)
    for (slot, shot), sides in groups.items():
        end = next((x for x in cuts if x > shot), n)
        for side, terms in enumerate(sides):
            hip, knee, ankle = CHAINS[side]
            foot = list(FEET[side])
            valid = np.isfinite(body[shot:end, slot][:, [hip, knee, ankle, *foot]]).all(
                axis=(1, 2)
            )
            for lo, hi in (
                np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
                + shot
            ):
                if hi - lo < 3:
                    continue
                selected = [t for t in terms if lo <= t[1] < hi]
                offsets = shoe_offsets(
                    data,
                    body[lo:hi, slot],
                    ankle,
                    foot,
                    fps,
                    selected,
                    lo,
                    headings.get((slot, side), {}),
                )
                for feature, i, xy, floor, _ in selected:
                    if not floor:
                        continue
                    k = i - lo
                    offset = offsets[k, {"heel": 0, "ball": 1}.get(feature, 0)]
                    if feature == "tip":
                        offset = offsets[k, 2:].mean(axis=0)
                    origin = data["camera_origin"][i]
                    axes = data["camera_axes"][i]
                    uv = (xy - data["size"] / 2) / (data["focal"][i] * data["size"][0])
                    ray = axes @ np.array([uv[0], 1.0, -uv[1]])
                    if ray[2] >= -1e-8:
                        continue
                    distance = (offset[2] - np.min(offsets[k, :, 2]) - origin[2]) / ray[
                        2
                    ]
                    if distance <= 0:
                        continue
                    ankle_target = origin + distance * ray - offset
                    points = body[i, slot, [hip, knee, ankle]]
                    reach = np.linalg.norm(points[1] - points[0]) + np.linalg.norm(
                        points[2] - points[1]
                    )
                    vector = ankle_target - points[0]
                    norm = np.linalg.norm(vector)
                    if norm < 1e-8:
                        continue
                    req[i].append((slot, vector / norm, norm - reach + 0.001))
    return req


def _smooth_shift(length, fps, terms, prior_scale=0.08, screen_terms=()):
    # A shared root displacement is optimized over the full continuous segment.
    # Hinge penalties apply only to unreachable observed support positions.
    if not terms or not any(x[2] > 0 for x in terms):
        return np.zeros((length, 3))
    eye = sparse.eye(length, format="csr")
    d1 = sparse.diags([-1.0, 1.0], [0, 1], shape=(length - 1, length), format="csr")
    d2 = sparse.diags(
        [1.0, -2.0, 1.0], [0, 1, 2], shape=(max(0, length - 2), length), format="csr"
    )
    base = (
        eye / (prior_scale**2)
        + (d1.T @ d1) * (fps / 0.65) ** 2
        + (d2.T @ d2) * (fps**2 / 2.8) ** 2
    )
    H = sparse.kron(base, sparse.eye(3), format="csr")
    if screen_terms:
        frames_s = np.array([v[0] for v in screen_terms])
        vec = np.array([v[1] for v in screen_terms]) / 12.0
        cols_s = (frames_s[:, None] * 3 + np.arange(3)).ravel()
        Q = sparse.coo_matrix(
            (vec.ravel(), (np.repeat(np.arange(len(vec)), 3), cols_s)),
            shape=(len(vec), length * 3),
        ).tocsr()
        H = H + Q.T @ Q
        # Preserve the existing image-space upper-body fit; these terms do
        # not invent a new root adjustment when support is already reachable.
    frames = np.array([x[0] for x in terms])
    normals = np.array([x[1] for x in terms])
    deficit = np.array([x[2] for x in terms])
    rows = np.repeat(np.arange(len(terms)), 3)
    cols = (frames[:, None] * 3 + np.arange(3)).ravel()
    A = sparse.coo_matrix(
        (normals.ravel(), (rows, cols)), shape=(len(terms), length * 3)
    ).tocsr()
    estimate = np.zeros(length * 3)
    penalty = 1e6

    def objective(x):
        slack = np.maximum(deficit - A @ x, 0)
        return (x @ (H @ x) + penalty * (slack @ slack)) * 0.5

    for _ in range(24):
        slack = deficit - A @ estimate
        active = slack > 0
        B = A[active]
        gradient = H @ estimate - penalty * (B.T @ slack[active])
        step = spsolve((H + penalty * (B.T @ B)).tocsc(), -gradient)
        energy = objective(estimate)
        factor = 1.0
        while factor > 1e-4 and objective(estimate + factor * step) > energy:
            factor *= 0.5
        estimate += factor * step
        if np.max(np.abs(factor * step)) < 1e-6:
            break
    estimate = estimate.reshape(length, 3)
    # Incompatible contacts must not force an unbounded or instantaneous root
    # jump. The remaining residual is measured downstream, not hidden.
    # The calibrated reprojection cost and body-scale prior penalize
    # translation. A second frame-wise clipping pass would reintroduce a
    # reach deficit for sustained real support.
    estimate = gaussian_filter1d(estimate, max(0.5, fps * 0.06), axis=0, mode="nearest")
    return estimate


def correct_support_sequence(data, tracks, pages, labels):
    """Return corrected data; preserve contacts between people by shared shifts."""
    if not tracks:
        return data
    body = data["xyz"].copy()
    n, people = body.shape[:2]
    fps = float(data["fps"])
    groups, headings = group_tracks(data, tracks, labels)
    requests = defaultdict(list, _contacts(data, body, groups, headings))
    # Other already-confirmed feet constrain root movement as well. A common
    # couple translation must not make either support limb unreachable.
    for i, page in enumerate(pages[:n]):
        for slot, actor in enumerate(data["actor_ids"]):
            grounded = set(page.get("floor_contacts", {}).get(str(actor), ()))
            for side, (hip, knee, ankle) in enumerate(CHAINS):
                foot = list(FEET[side])
                if not grounded.intersection(foot):
                    continue
                xyz = body[i, slot, [hip, knee, ankle]]
                if not np.isfinite(xyz).all():
                    continue
                reach = np.linalg.norm(xyz[1] - xyz[0]) + np.linalg.norm(
                    xyz[2] - xyz[1]
                )
                delta = xyz[2] - xyz[0]
                distance = np.linalg.norm(delta)
                if distance > 1e-8:
                    requests[i].append(
                        (slot, delta / distance, distance - reach + 0.001)
                    )
    shifts = np.zeros((n, people, 3))
    actors = {int(v): i for i, v in enumerate(data["actor_ids"])}
    cuts = np.unique(np.r_[data["cuts"], n]).astype(int)
    for shot, end in zip(cuts, cuts[1:]):
        parent = list(range(people))

        def root(i):
            while parent[i] != i:
                i = parent[i]
            return i

        for page in pages[shot:end]:
            for link in page.get("links", []):
                for kind in ("hands", "surface", "limb_contact"):
                    pair = link.get(kind)
                    if pair and int(pair[0][0]) in actors and int(pair[1][0]) in actors:
                        a, b = (actors[int(v[0])] for v in pair)
                        parent[root(a)] = root(b)
        for component in {root(a) for a in range(people)}:
            members = [a for a in range(people) if root(a) == component]
            # Never propagate through absence. Membership changes split a run.
            active = np.isfinite(body[shot:end, members, 0]).all(axis=2)
            codes = (active * (1 << np.arange(len(members)))).sum(axis=1)
            bounds = np.r_[0, np.flatnonzero(np.diff(codes)) + 1, end - shot]
            for l, r in zip(bounds, bounds[1:]):
                present = [a for j, a in enumerate(members) if codes[l] & (1 << j)]
                if not present or r - l < 3:
                    continue
                lo, hi = shot + l, shot + r
                terms = [
                    (i - lo, normal, deficit)
                    for i in range(lo, hi)
                    for a, normal, deficit in requests.get(i, [])
                    if a in present
                ]
                lengths = []
                for a in present:
                    for hip, knee, ankle in CHAINS:
                        chain = body[lo:hi, a][:, [hip, knee, ankle]]
                        lengths.extend(
                            np.linalg.norm(np.diff(chain, axis=1), axis=2).sum(axis=1)
                        )
                finite = np.asarray(lengths)
                finite = finite[np.isfinite(finite)]
                limit = 0.1 * np.median(finite) if len(finite) else 0.08
                # Penalize shifts that contradict directly seen head and torso
                # landmarks of either connected dancer in the source image.
                screen_terms = []
                if "observed_px" in data and "landmark_origin" in data:
                    for i in range(lo, hi):
                        origin = data["camera_origin"][i]
                        axes = data["camera_axes"][i]
                        scale = data["focal"][i] * data["size"][0]
                        for a in present:
                            for joint in (0, 7, 8, 9, 10, 11, 14, 17):
                                if data["landmark_origin"][i, a, joint] != 1:
                                    continue
                                point = body[i, a, joint]
                                xy = data["observed_px"][i, a, joint]
                                if (
                                    not np.isfinite(point).all()
                                    or not np.isfinite(xy).all()
                                ):
                                    continue
                                local = (point - origin) @ axes
                                depth = local[1]
                                if depth <= 0.05:
                                    continue
                                jx = scale * (
                                    axes[:, 0] / depth
                                    - local[0] * axes[:, 1] / depth**2
                                )
                                jy = -scale * (
                                    axes[:, 2] / depth
                                    - local[2] * axes[:, 1] / depth**2
                                )
                                screen_terms.extend(
                                    (
                                        (i - lo, jx),
                                        (i - lo, jy),
                                    )
                                )
                displacement = _smooth_shift(
                    hi - lo, fps, terms, prior_scale=limit, screen_terms=screen_terms
                )
                edge = np.minimum(np.arange(hi - lo), np.arange(hi - lo)[::-1])
                ramp = np.clip(edge / max(1.0, fps * 0.2), 0, 1)
                displacement *= ((3 - 2 * ramp) * ramp * ramp)[:, None]
                shifts[lo:hi, present] = displacement[:, None, :]
    before = body.copy()
    body += shifts[:, :, None]
    unsatisfied = np.zeros((n, people, 2), bool)
    for slot, actor in enumerate(data["actor_ids"]):
        for side, chain in enumerate(CHAINS):
            foot = list(FEET[side])
            ankle = chain[2]
            for i in np.flatnonzero(np.linalg.norm(shifts[:, slot], axis=1) > 1e-8):
                if not np.isfinite(body[i, slot, [*chain, *foot]]).all():
                    continue
                grounded = set(pages[i].get("floor_contacts", {}).get(str(actor), ()))
                confirmed = bool(grounded.intersection(foot))
                old_floor = min(0.0, float(np.min(before[i, slot, foot, 2])))
                current = float(np.min(body[i, slot, foot, 2]))
                if not confirmed and current >= old_floor - 1e-6:
                    continue
                pose = body[i : i + 1, slot].copy()
                target = (
                    before[i : i + 1, slot, ankle].copy()
                    if confirmed
                    else pose[:, ankle].copy()
                )
                if not confirmed:
                    target[:, 2] += old_floor - current
                solve_limb(pose, chain, target, foot)
                if confirmed and np.linalg.norm(pose[0, ankle] - target[0]) > 1e-4:
                    unsatisfied[i, slot, side] = True
                body[i, slot] = pose[0]
    return dict(
        data,
        xyz=body,
        support_sequence_shift=shifts.astype("f4"),
        support_sequence_conflict=unsatisfied,
    )


def _continuous_bend_guide(pose, target, chain, frames, fps):
    """Infer a smooth knee pole in the body-relative plane normal to the leg."""
    from limb_fit import unit

    hip, knee, _ = chain
    axis = unit(target - pose[:, hip])
    lateral = unit(pose[:, 4] - pose[:, 1])
    up = unit(pose[:, 8] - pose[:, 0])
    forward = unit(np.cross(lateral, up))
    forward[~np.isfinite(forward).all(axis=1)] = [0.0, -1.0, 0.0]
    lateral[~np.isfinite(lateral).all(axis=1)] = [1.0, 0.0, 0.0]
    first = forward - axis * np.sum(forward * axis, axis=1)[:, None]
    bad = np.linalg.norm(first, axis=1) < 1e-5
    if bad.any():
        fallback = (
            lateral[bad] - axis[bad] * np.sum(lateral[bad] * axis[bad], axis=1)[:, None]
        )
        first[bad] = fallback
    first = unit(first)
    second = unit(np.cross(axis, first))
    bend = pose[:, knee] - pose[:, hip]
    bend -= axis * np.sum(bend * axis, axis=1)[:, None]
    length = np.linalg.norm(pose[:, knee] - pose[:, hip], axis=1)
    reliability = np.linalg.norm(bend, axis=1) / np.maximum(length, 1e-8)
    angles = np.arctan2(np.sum(bend * second, axis=1), np.sum(bend * first, axis=1))
    result = np.zeros(len(frames))
    bounds = np.r_[0, np.flatnonzero(np.diff(frames) > 1) + 1, len(frames)]
    for lo, hi in zip(bounds, bounds[1:]):
        good = np.flatnonzero(reliability[lo:hi] > 0.06)
        if not len(good):
            continue
        unwrapped = np.unwrap(angles[lo:hi][good])
        estimate = np.interp(np.arange(hi - lo), good, unwrapped)
        result[lo:hi] = gaussian_filter1d(
            estimate, max(0.5, fps * 0.12), mode="nearest"
        )
    return (
        pose[:, hip]
        + np.cos(result)[:, None] * first
        + np.sin(result)[:, None] * second
    )


def support_transition(lo, hi, ids, values, lifted, fps):
    """C1 correction through support, with reach-dependent approach duration."""
    knots = dict(zip(ids, values))
    # A large inferred depth change cannot start and stop in a fixed number
    # of frames. A rest-to-rest cubic's peak acceleration is 6*d/T**2.
    duration = np.ceil(fps * np.sqrt(6 * np.linalg.norm(values, axis=1) / 5.0)).astype(
        int
    )
    duration = np.maximum(duration, max(2, round(fps * 0.12)))
    zeros = {lo, hi - 1, *lifted}
    for j, i in enumerate(ids):
        before = i - duration[j]
        after = i + duration[j]
        if j == 0 or before > ids[j - 1] + duration[j - 1]:
            zeros.update([before - 1, before])
        if j + 1 == len(ids) or after < ids[j + 1] - duration[j + 1]:
            zeros.update([after, after + 1])
    for i in zeros:
        if lo <= i < hi and i not in knots:
            knots[i] = np.zeros(3)
    times = sorted(knots)
    if len(times) == 1:
        return np.array([knots[times[0]]])
    return PchipInterpolator(times, [knots[i] for i in times], axis=0)(
        np.arange(lo, hi)
    )


def pin_grounded_sequence(data, tracks, pages, labels):
    """Constrain traced grounded features while retaining fixed leg lengths.

    A camera ray plus the rigid feature's height above the lowest sole yields a
    ground target. When unreachable, choose the closest point *on that ray*
    inside the leg reach; if the ray misses the reach sphere, use its nearest
    point and the analytic limb solver's nearest attainable endpoint instead.
    The latter is explicitly marked as a conflict, not an exact observation.
    """
    from screenfit import project

    if not tracks:
        return data
    body = data["xyz"].copy()
    n, people = body.shape[:2]
    fps = float(data["fps"])
    slots = {int(a): i for i, a in enumerate(data["actor_ids"])}
    grounded = defaultdict(list)
    lifted = set()
    for (actor, shot, track, feature), points in tracks.items():
        a = slots[int(actor)]
        side = labels[(actor, shot, track)]
        for i, item in points.items():
            key = (a, side, int(i))
            if item["state"] == "floor":
                grounded[key].append((feature, np.asarray(item["xy"], float)))
            elif item["state"] == "lifted":
                lifted.add(key)
    targets = {}
    conflict = np.zeros((n, people, 2), np.uint8)
    for (a, side, i), features in grounded.items():
        if (a, side, i) in lifted:
            continue
        hip, knee, ankle = CHAINS[side]
        foot = list(FEET[side])
        pose = body[i, a]
        if not np.isfinite(pose[[hip, knee, ankle, *foot]]).all():
            continue
        offsets = pose[foot] - pose[ankle]
        reach = (
            np.linalg.norm(pose[knee] - pose[hip])
            + np.linalg.norm(pose[ankle] - pose[knee])
            - 1e-6
        )
        choices = []
        ray_conflict = False
        for feature, xy in features:
            off = offsets[{"heel": 0, "ball": 1}.get(feature, 0)]
            if feature == "tip":
                off = offsets[2:].mean(axis=0)
            origin = data["camera_origin"][i]
            axes = data["camera_axes"][i]
            uv = (xy - data["size"] / 2) / (data["focal"][i] * data["size"][0])
            ray = axes @ np.array([uv[0], 1.0, -uv[1]])
            ray /= max(np.linalg.norm(ray), 1e-12)
            if abs(ray[2]) < 1e-8:
                continue
            feature_height = off[2] - np.min(offsets[:, 2])
            floor_depth = (feature_height - origin[2]) / ray[2]
            if floor_depth <= 0:
                continue
            # ankle(t)=origin+t*ray-off, clipped to its reach sphere.
            relative = origin - off - pose[hip]
            center = -relative @ ray
            radius2 = reach**2 - np.linalg.norm(relative + center * ray) ** 2
            if radius2 < 0:
                depth = max(0.0, center)
                ray_conflict = True
            else:
                span = np.sqrt(radius2)
                if center + span < 0:
                    depth = 0.0
                    ray_conflict = True
                else:
                    depth = np.clip(floor_depth, max(0.0, center - span), center + span)
            choices.append(origin + depth * ray - off)
        if not choices:
            continue
        # Multiple measured features may describe an inconsistent orientation;
        # a single arbitrary point must not force an impossible rigid shoe.
        if (
            len(choices) > 1
            and np.max(
                np.linalg.norm(np.asarray(choices) - np.mean(choices, axis=0), axis=1)
            )
            > 0.025
        ):
            conflict[i, a, side] = 2
            continue
        targets[a, side, i] = np.mean(choices, axis=0) - pose[ankle]
        if ray_conflict:
            conflict[i, a, side] = 1
    changes = np.zeros(body.shape[:2] + (2,), np.uint8)
    limits = np.unique(np.r_[data["cuts"], n]).astype(int)
    for a in range(people):
        for side in range(2):
            hip, knee, ankle = CHAINS[side]
            foot = list(FEET[side])
            for start, end in zip(limits, limits[1:]):
                valid = np.isfinite(
                    body[start:end, a][:, [hip, knee, ankle, *foot]]
                ).all(axis=(1, 2))
                for lo, hi in (
                    np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
                    + start
                ):
                    ids = np.array(
                        sorted(
                            i
                            for aa, ss, i in targets
                            if aa == a and ss == side and lo <= i < hi
                        ),
                        int,
                    )
                    if not len(ids):
                        continue
                    values = np.array([targets[a, side, i] for i in ids])
                    off = [
                        i
                        for aa, ss, i in lifted
                        if aa == a and ss == side and lo <= i < hi
                    ]
                    correction = support_transition(lo, hi, ids, values, off, fps)
                    active = np.flatnonzero(np.linalg.norm(correction, axis=1) > 1e-7)
                    if not len(active):
                        continue
                    frames = active + lo
                    pose = body[frames, a].copy()
                    target = pose[:, ankle] + correction[active]
                    # solve_limb preserves both lengths and the smooth solved knee
                    # bend plane; it also carries all rigid foot points together.
                    guide = _continuous_bend_guide(
                        pose, target, (hip, knee, ankle), frames, fps
                    )
                    solve_limb(pose, (hip, knee, ankle), target, foot, bend=guide)
                    body[frames, a] = pose
                    changes[frames, a, side] = 2
                    changes[ids, a, side] = 1
    xy, _ = project(data, body)
    return dict(
        data,
        xyz=body,
        projected_px=xy.astype("f4"),
        ground_pin_origin=changes,
        ground_pin_conflict=conflict,
    )
