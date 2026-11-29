"""Apply a directly observed two-hand contact through camera-ray reachability."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

import anatomy as A
from limb_fit import solve_limb
from knee_trajectory import solve_bend_path
from screenfit import project


def fit_ray_contacts(data, pages):
    body = data["xyz"].copy().astype(float)
    slots = {int(actor): i for i, actor in enumerate(data["actor_ids"])}
    active = []
    for frame, page in enumerate(pages):
        if page.get("interpolated"):
            continue
        for link in page.get("links", ()):
            if "hands" not in link or "touch_xy" not in link:
                continue
            if link.get("touch_xy_verified") is not True:
                continue
            pair = []
            for actor, joint in link["hands"]:
                side = next(
                    (i for i, palm in enumerate(A.PALMS) if palm[0] == joint), None
                )
                if actor not in slots or side is None:
                    break
                pair.append((slots[actor], side, joint))
            if len(pair) == 2 and pair[0][0] != pair[1][0]:
                active.append((frame, pair, np.asarray(link["touch_xy"], float)))
    records = []
    for frame, pair, pixel in active:
        axes, origin = data["camera_axes"][frame], data["camera_origin"][frame]
        scale = float(data["focal"][frame] * data["size"][0])
        uv = (pixel - data["size"] / 2) / scale * [1, -1]
        ray = axes @ np.array([uv[0], 1.0, uv[1]])
        ray /= np.linalg.norm(ray)
        bounds, depth, usable = [], [], True
        for slot, side, joint in pair:
            chain = ((11, 12, 13), (14, 15, 16))[side]
            pose = body[frame, slot]
            if not np.isfinite(pose[list(chain) + [joint]]).all():
                usable = False
                break
            shoulder, elbow, wrist = chain
            offset = pose[joint] - pose[wrist]
            reach = np.linalg.norm(pose[elbow] - pose[shoulder]) + np.linalg.norm(
                pose[wrist] - pose[elbow]
            )
            delta = pose[shoulder] - origin + offset
            along = np.dot(delta, ray)
            perpendicular = np.linalg.norm(delta - along * ray)
            if perpendicular >= reach:
                usable = False
                break
            half = np.sqrt(reach * reach - perpendicular * perpendicular)
            bounds.append((along - half, along + half))
            depth.append(np.dot(pose[joint] - origin, ray))
        if not usable:
            continue
        lower = max(value[0] for value in bounds) + 1e-4
        upper = min(value[1] for value in bounds) - 1e-4
        if lower >= upper:
            continue
        distance = np.clip(np.mean(depth), lower, upper)
        records.append((frame, pair, origin + ray * distance))
    if not records:
        return data
    # Fit motion corrections on complete contiguous observed runs. The sampled
    # correction is smoothed; it is faded at run boundaries and never across cuts.
    cuts = set(map(int, data["cuts"]))
    groups = []
    by_pair = {}
    for record in records:
        by_pair.setdefault(tuple(record[1]), []).append(record)
    for pair_records in by_pair.values():
        pair_records.sort(key=lambda record: record[0])
        previous = None
        for record in pair_records:
            if previous is None or record[0] != previous + 1 or record[0] in cuts:
                groups.append([])
            groups[-1].append(record)
            previous = record[0]
    source = body.copy()
    trusted = data["status"].copy()
    for frame, page in enumerate(pages):
        for actor, joints in page.get("untrusted_landmarks", {}).items():
            if int(actor) in slots:
                trusted[frame, slots[int(actor)], joints] = 0
    bend_data = dict(data, status=trusted)
    changed = np.zeros(len(body), bool)
    for group in groups:
        if len(group) < 3:
            continue
        frames = np.array([row[0] for row in group])
        pair = group[0][1]
        target = np.array([row[2] for row in group])
        fade = max(1, round(float(data["fps"]) * 0.15))
        t = np.minimum(np.arange(len(group)) + 1, np.arange(len(group), 0, -1))
        weight = np.minimum(t / fade, 1.0)
        weight = weight * weight * (3 - 2 * weight)
        for slot, side, joint in pair:
            chain = ((11, 12, 13), (14, 15, 16))[side]
            poses = source[frames, slot].copy()
            displacement = target - poses[:, joint]
            displacement = gaussian_filter1d(displacement, 1.0, axis=0, mode="nearest")
            desired = poses[:, chain[-1]] + displacement * weight[:, None]
            desired = gaussian_filter1d(desired, 1.2, axis=0, mode="nearest")
            nonzero = weight > 1e-8
            if nonzero.any():
                moving = poses[nonzero].copy()
                solve_limb(moving, chain, desired[nonzero], list(A.PALMS[side]))
                poses[nonzero] = moving
            for updated_joint in (chain[1], chain[2], *A.PALMS[side]):
                body[frames, slot, updated_joint] = poses[:, updated_joint]
            reference = gaussian_filter1d(
                poses[:, chain[1]], 2.0, axis=0, mode="nearest"
            )
            points, _ = solve_bend_path(
                poses,
                chain,
                bend_data,
                slice(frames[0], frames[-1] + 1),
                slot,
                pages[frames[0] : frames[-1] + 1],
                reference,
                0.09,
                False,
            )
            body[frames, slot, chain[1]] = np.where(
                nonzero[:, None], points, poses[:, chain[1]]
            )
        changed[frames] = True
    projected, _ = project(data, body)
    return dict(
        data,
        xyz=body.astype(data["xyz"].dtype),
        projected_px=projected.astype("f4"),
        ray_contact_candidate=changed,
    )
