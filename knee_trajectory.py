"""Fit an articulated bend through a continuous shot, preserving both segment lengths."""

import numpy as np

import anatomy
from stage_camera import observed_floor
from direct_frame_pose import (
    CONTOUR_ERROR_PX, VISIBLE_ERROR_PX, KNEE_REVERSE_MARGIN, KNEE_REVERSE_WEIGHT,
    centerline_offsets, image_region_edges, shin_sole_excess, sole_normal, torso_ray_hits,
)


def joint_locked(row, actor, joint, preserve_visible):
    """Keep the joint solution from the interaction fit when another limb depends on it."""
    if joint in row.get("floor_contacts", {}).get(str(actor), ()):
        return True
    if any(joint == entry["joint"] for entry in row.get("floor_surfaces", {}).get(str(actor), ())):
        return True
    if any(joint in strip["joints"] for strip in row.get("limb_contours", {}).get(str(actor), ())):
        return True
    for link in row.get("links", ()):
        if "limb_contact" in link:
            contact, (owner, first, last) = link["limb_contact"]
            if tuple(contact) == (actor, joint):
                return True
            if actor == owner and joint in (first, last):
                return True
    limbs = [item["limb"] for item in row.get("visible_limbs", ())] if preserve_visible else []
    for who, regions in row.get("occlusions", {}).items():
        limbs.extend(r["by_limb"] for r in regions if "by_limb" in r)
        if int(who) == actor and any(joint in r.get("hidden_limb", ()) for r in regions):
            return True
    return any(owner == actor and joint in (first, last) for owner, first, last in limbs)


def interacts_with_leg(row, actor, knee):
    return joint_locked(row, actor, knee, preserve_visible=True)


def foreground_depth_error(candidates, end, torso, origin, axes, focal, size):
    """Sample the observed sleeve against the partner at each candidate's own image location."""
    t = np.linspace(.12, .88, 5)[None, :, None]
    samples = candidates[:, None] * (1-t) + end * t
    cam = (samples - origin) @ axes
    xy = cam[..., [0, 2]] / np.maximum(cam[..., 1:2], .05) * focal * size[0] * [1, -1] + size / 2
    _, _, depth = torso_ray_hits(torso, xy.reshape(-1, 2), axes, origin, focal, size)
    return np.maximum(0, cam[..., 1] + .018 - depth.reshape(cam.shape[:2]))


def solve_bend_path(pose, chain, data, frames, slot, rows, smooth, timescale, fixed_first):
    """Keep both bone lengths exact and choose the bends jointly across a continuous shot."""
    start, joint, end = chain
    is_knee = joint in (2, 5)
    key = str(data["actor_ids"][slot])
    pose = pose.astype(float)
    axis = pose[:, end] - pose[:, start]
    axis_length = np.linalg.norm(axis, axis=1)
    axis /= np.maximum(axis_length[:, None], 1e-10)
    first_segment = pose[:, joint] - pose[:, start]
    center = pose[:, start] + axis * np.sum(axis * first_segment, axis=1, keepdims=True)
    radius = pose[:, joint] - center
    tangent = np.cross(axis, radius)
    forward = pose[:, anatomy.PELVIS] - pose[:, 0]
    forward /= np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-10)
    original_bend = np.sum(radius * forward, axis=1)
    original_length_sq = np.maximum(np.sum(first_segment**2, axis=1), 1e-8)
    focal = data["focal"][frames] * data["size"][0]
    observations = np.nan_to_num(data["observed_px"][frames, slot, joint])
    status = data["status"][frames, slot, joint]
    sigma = np.where(status == 1, VISIBLE_ERROR_PX, CONTOUR_ERROR_PX)
    fixed = np.array([joint_locked(row, int(key), joint, preserve_visible=is_knee) for row in rows])
    visible_segments = []
    if not is_knee:
        actors = list(data["actor_ids"])
        for i, row in enumerate(rows):
            for item in row.get("visible_limbs", ()):
                who, a, b = item["limb"]
                if who != int(key) or joint not in (a, b):
                    continue
                frame = frames.start + i
                endpoint = pose[i, b if a == joint else a]
                for body in item["bodies"]:
                    torso = data["xyz"][frame, actors.index(body)]
                    args = (endpoint, torso, data["camera_origin"][frame], data["camera_axes"][frame],
                            data["focal"][frame], data["size"])
                    initial = foreground_depth_error(pose[i, joint:joint+1], *args)[0]
                    visible_segments.append((i, args, initial))
    outlines = []
    for i, row in enumerate(rows):
        for region in (*row.get("occlusions", {}).get(key, ()),
                       *row.get("landmark_bounds", {}).get(key, ())):
            if joint not in region["joints"]:
                continue
            if any(k in region for k in ("by", "by_head", "by_limb")):
                fixed[i] = True
            outlines.append((i, *image_region_edges(region, data["size"])))
    fixed |= axis_length < 1e-10
    fixed[0] |= fixed_first

    def project(points):
        camera = np.einsum(
            "tki,tij->tkj", points - data["camera_origin"][frames, None],
            data["camera_axes"][frames],
        )
        xy = camera[:, :, [0, 2]] / np.maximum(camera[:, :, 1:2], .05)
        return xy * focal[:, None, None] * [1, -1] + data["size"] / 2

    original_pixels = project(pose[:, joint, None])[:, 0]
    centerlines = []
    endpoints = project(pose[:, [start, end]])
    for i, row in enumerate(rows):
        for line in row.get("limb_centerlines", {}).get(key, ()):
            pair = tuple(line["joints"])
            if pair in ((start, joint), (joint, end)):
                other = endpoints[i, int(pair[0] == joint)]
                centerlines.append((i, other, np.asarray(line["xy"]), line["sigma_px"]))
    original_error = np.linalg.norm(original_pixels - observations, axis=-1)
    floor_known = np.array([observed_floor(row) for row in rows])[:, None]
    original_clearance = pose[:, joint, 2:3] - anatomy.FLOOR_RADII[joint]
    motion_scale = anatomy.JOINT_RADIUS / (float(data["fps"]) * timescale)
    if is_knee:
        foot = anatomy.FEET[int(joint == 2)]
        sole_up = sole_normal(pose, foot)[:, None]
        foot_length = np.linalg.norm(pose[:, foot[1]] - pose[:, foot[0]], axis=-1)[:, None]
        contacts = [row.get("floor_contacts", {}).get(key, ()) for row in rows]
        planted = np.array([foot[0] in c and any(j in c for j in foot[1:]) for c in contacts])[:, None]

    def select(angles):
        offset = (
            radius[:, None] * np.cos(angles)[..., None]
            + tangent[:, None] * np.sin(angles)[..., None]
        )
        points = center[:, None] + offset
        pixels = project(points)
        errors = np.linalg.norm(pixels - observations[:, None], axis=-1)
        # The original solution is always a candidate. A measured landmark
        # cannot become less accurate in order to buy temporal smoothness.
        cost = np.sum((offset - radius[:, None])**2, axis=2) / original_length_sq[:, None]
        cost += (errors / sigma[:, None])**2 * (status[:, None] > 0)
        cost[(status[:, None] > 0) & (errors > original_error[:, None] + 1e-5)] = np.inf
        clearance = points[:, :, 2] - anatomy.FLOOR_RADII[joint]
        cost[floor_known & (clearance < np.minimum(original_clearance, 0.) - 1e-6)] = np.inf
        cost += floor_known * anatomy.floor_penetration(clearance)**2
        if is_knee:
            bend = np.einsum("tki,ti->tk", offset, forward)
            reverse = bend - np.minimum(original_bend, 0)[:, None] + KNEE_REVERSE_MARGIN
            cost += (KNEE_REVERSE_WEIGHT * np.minimum(0, reverse))**2
            cost += shin_sole_excess(points - pose[:, None, end], sole_up, foot_length, planted)**2
        for i, args, initial in visible_segments:
            behind = foreground_depth_error(points[i], *args)
            # The original candidate is available. Reject newly hidden samples
            # and penalize any pre-existing sleeve penetration that remains.
            cost[i, (behind > initial + 1e-6).any(axis=1)] = np.inf
            cost[i] += np.sum((behind / anatomy.JOINT_RADIUS)**2, axis=1)
        for i, normal, edge in outlines:
            outside = np.minimum(pixels[i] @ normal.T - edge, 0)
            cost[i] += np.sum(outside**2, axis=1)
        for i, other, samples, uncertainty in centerlines:
            error = centerline_offsets(pixels[i], other, samples)
            cost[i] += np.sum((error / uncertainty)**2, axis=(1, 2))
        cost[fixed[:, None] & (np.abs(angles) > 1e-12)] = np.inf

        # Match velocities relative to a smooth reference. Backtracking uses
        # evidence on both sides of an occlusion or an ambiguous projection.
        correction = points - smooth[:, None]
        score = cost[0].copy()
        back = np.zeros(angles.shape, dtype=np.intp)
        columns = np.arange(angles.shape[1])
        for i in range(1, len(pose)):
            shift = correction[i, :, None] - correction[i-1, None, :]
            transitions = score[None, :] + np.sum(shift**2, axis=-1) / motion_scale**2
            back[i] = np.argmin(transitions, axis=1)
            score = cost[i] + transitions[columns, back[i]]
        best = np.empty(len(pose), dtype=np.intp)
        best[-1] = score.argmin()
        for i in range(len(pose) - 1, 0, -1):
            best[i-1] = back[i, best[i]]
        selected = (np.arange(len(pose)), best)
        return angles[selected], points[selected], pixels[selected]

    circumference = 2 * np.pi * np.linalg.norm(radius, axis=1).max()
    count = max(8, int(np.ceil(circumference / anatomy.JOINT_RADIUS)))
    increment = 2 * np.pi / count
    coarse = np.broadcast_to(np.arange(count) * increment, (len(pose), count))
    angles, _, _ = select(coarse)
    fine = angles[:, None] + np.linspace(-increment, increment, 9)[None, :]
    _, points, pixels = select(np.column_stack((np.zeros(len(pose)), fine)))
    return points, pixels
