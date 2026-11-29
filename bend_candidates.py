"""Select whole-limb poses across time, including the unmodified fit as a candidate."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from direct_frame_pose import (
    CONTOUR_ERROR_PX,
    VISIBLE_ERROR_PX,
    centerline_offsets,
    image_region_edges,
    partial_limb_residual,
)
import anatomy
from knee_trajectory import joint_locked
from limb_fit import unit


def observation_reliability(measured, valid, reference, sigma):
    """Downweight isolated innovations in marked-minus-fitted screen position.

    Both neighboring measurements must exist and agree on the local trajectory.
    This is a fitting weight; the original observation stays in the audit.
    """
    residual = measured - reference
    confidence = np.ones(valid.shape)
    innovation = np.linalg.norm(
        residual[1:-1] - (residual[:-2] + residual[2:]) / 2, axis=-1
    )
    neighborhood = np.linalg.norm(residual[2:] - residual[:-2], axis=-1)
    uncertainty = np.maximum(3 * sigma[1:-1], neighborhood)
    ratio = np.maximum(1.0, innovation / uncertainty)
    both = valid[1:-1] & valid[:-2] & valid[2:]
    confidence[1:-1] = np.where(both, 1 / ratio**2, 1.0)
    return confidence


def choose_path(source, proposal, data, frames, slot, chain, surface, pages):
    base, mid, end = chain
    n = len(source)
    actor = int(data["actor_ids"][slot])
    key = str(actor)
    root = source[:, base]
    joints = [mid, end, *surface]
    axis = unit(source[:, end] - root)
    offset = source[:, mid] - root
    center = root + axis * (axis * offset).sum(axis=1)[:, None]
    radius = source[:, mid] - center
    # Sampling on the intersection of the hip and ankle spheres keeps both
    # bone lengths exact, even when the shoe is hidden or constrained.
    angles = np.arange(-np.pi, np.pi, np.pi / 12)
    swings = center[:, None] + radius[:, None] * np.cos(angles)[None, :, None]
    swings += np.cross(axis, radius)[:, None] * np.sin(angles)[None, :, None]
    candidates = np.repeat(source[:, None, joints, :], len(angles) + 2, axis=1)
    candidates[:, 1:-1, 0] = swings
    candidates[:, -1] = proposal[:, joints]
    axes = data["camera_axes"][frames]
    origin = data["camera_origin"][frames]
    local = np.einsum("ftjk,fkl->ftjl", candidates - origin[:, None, None], axes)
    scale = data["focal"][frames] * data["size"][0]
    uv = local[:, :, :, [0, 2]] / np.maximum(local[:, :, :, 1, None], 0.05)
    uv = uv * scale[:, None, None, None] * [1, -1] + data["size"] / 2
    measured = data["observed_px"][frames, slot][:, joints]
    states = data["status"][frames, slot][:, joints]
    origins = data["landmark_origin"][frames, slot][:, joints]
    valid = (states > 0) & np.isin(origins, (1, 2)) & np.isfinite(measured).all(axis=2)
    sigma = np.where(states == 1, VISIBLE_ERROR_PX, CONTOUR_ERROR_PX) * np.where(
        origins == 2, 2, 1
    )
    reliable = observation_reliability(measured, valid, uv[:, 0], sigma)
    error = np.where(
        valid[:, None, :], np.linalg.norm(uv - measured[:, None], axis=-1), 0
    )

    def robust(x):
        return 2 * (np.hypot(1, x) - 1)

    cost = (robust(error / sigma[:, None]) * reliable[:, None]).sum(axis=2)
    reach = np.median(
        np.linalg.norm(offset, axis=1)
        + np.linalg.norm(source[:, end] - source[:, mid], axis=1)
    )
    cost += (
        np.linalg.norm(candidates[:, :, [0, 1]] - candidates[:, 0:1, [0, 1]], axis=-1)
        ** 2
    ).sum(axis=2) / (0.32 * reach) ** 2
    # Keep the same anatomical half-plane when the incoming fit clearly bends
    # in the performer's forward direction. Near extension its sign is ambiguous.
    if mid in (2, 5):
        forward = unit(source[:, anatomy.PELVIS] - source[:, 0])
        bend = np.einsum("nkj,nj->nk", candidates[:, :, 0] - center[:, None], forward)
        cost += (np.minimum(bend + 0.015, 0) / (0.045 * reach)) ** 2
    # Preserve an already-correct bilateral ordering where both anatomical
    # landmarks are separated by more than their combined reading uncertainty.
    if mid in (2, 5):
        for k, j in enumerate((mid, end)):
            opposite = j + 3 if mid == 2 else j - 3
            other = data["observed_px"][frames, slot, opposite, 0]
            pair_valid = valid[:, k] & np.isin(
                data["landmark_origin"][frames, slot, opposite], (1, 2)
            )
            margin = sigma[:, k] + np.where(
                data["status"][frames, slot, opposite] == 1,
                VISIBLE_ERROR_PX,
                CONTOUR_ERROR_PX,
            )
            separation = measured[:, k, 0] - other
            other_model = data["projected_px"][frames, slot, opposite, 0]
            order = (uv[:, :, k, 0] - other_model[:, None]) * np.sign(
                separation[:, None]
            )
            protected = pair_valid & (np.abs(separation) > margin) & (order[:, 0] > 0)
            cost[protected[:, None] & (order < 0)] = np.inf
    for i, page in enumerate(pages):
        for field in ("occlusions", "landmark_bounds"):
            for item in page.get(field, {}).get(key, ()):
                if mid in item["joints"]:
                    normals, limits = image_region_edges(item, data["size"])
                    excess = np.maximum(limits - uv[i, :, 0] @ normals.T, 0)
                    cost[i] += np.sum(excess**2, axis=1)
                    if any(k in item for k in ("by", "by_limb", "by_head")):
                        cost[i, 1:-1] = np.inf
        for item in page.get("limb_centerlines", {}).get(key, ()):
            if list(item["joints"]) == [mid, end]:
                diff = centerline_offsets(
                    uv[i, :, 0], uv[i, :, 1], np.array(item["xy"])
                )
                cost[i] += np.sum(
                    robust(np.linalg.norm(diff, axis=-1) / item["sigma_px"]), axis=1
                )
        for entry in page.get("limb_contours", {}).get(key, ()):
            if list(entry["joints"]) != [mid, end]:
                continue
            edge = np.array(entry["edge_xy"])
            dx, dy = edge[1] - edge[0]
            normal = np.array([-dy, dx]) / max(np.hypot(dx, dy), 1e-8)
            normal *= np.sign((entry["inside_xy"] - edge.mean(axis=0)) @ normal)
            residual = partial_limb_residual(
                uv[i, :, :2],
                local[i, :, :2, 1],
                edge,
                normal,
                anatomy.LIMB_RADIUS[(mid, end)] * scale[i],
            )
            cost[i] += (residual.reshape(len(residual), -1) ** 2).sum(
                axis=1
            ) / CONTOUR_ERROR_PX**2
        # A trace of this same shaft constrains its pixels above. A limb used
        # by the partner still keeps its already fitted interaction geometry.
        if joint_locked(
            {k: v for k, v in page.items() if k != "limb_contours"}, actor, mid, True
        ):
            cost[i, 1:-1] = np.inf
    back = np.zeros(cost.shape, dtype=int)
    scores = cost[0]
    # Camera-relative image velocity: compare against actual inter-frame
    # displacement when both ends are seen, otherwise use the local track trend.
    trend = gaussian_filter1d(
        uv[:, 0, :2], max(1.0, float(data["fps"]) * 0.09), axis=0, mode="nearest"
    )
    previous = np.nan_to_num(np.diff(measured[:, :2], axis=0))
    trust = (valid[1:, :2] & valid[:-1, :2]) * np.minimum(
        reliable[1:, :2], reliable[:-1, :2]
    )
    motion = trust[:, :, None] * previous + (1 - trust[:, :, None]) * np.diff(
        trend, axis=0
    )
    if "source_flow_px" in data:
        flow = data["source_flow_px"][frames, slot][1:, [mid, end]]
        motion = np.where(np.isfinite(flow), flow, motion)
    seconds = 1 / float(data["fps"])
    for i in range(1, n):
        residual = (uv[i, :, None, :2] - uv[i - 1, None, :, :2]) - motion[i - 1]
        pixel_unit = np.maximum(
            3.0,
            scale[i] / np.maximum(local[i, 0, :2, 1], 0.05) * reach * seconds * 0.65,
        )
        jump = np.sum((np.linalg.norm(residual, axis=-1) / pixel_unit) ** 2, axis=-1)
        xyz_step = (candidates[i, :, None, :2] - root[i]) - (
            candidates[i - 1, None, :, :2] - root[i - 1]
        )
        jump += robust(np.linalg.norm(xyz_step, axis=-1) / (reach * seconds * 1.4)).sum(
            axis=-1
        )
        # A measured movement is itself uncertain. Never introduce a worse
        # one-frame discontinuity than the incoming fit beyond its pixel
        # uncertainty. With no reliable flow, guard against a new impulse
        # relative to the local trajectory, independently of a single mark.
        trend_step = trend[i] - trend[i - 1]
        guard_motion = (
            np.where(np.isfinite(flow[i - 1]), flow[i - 1], trend_step)
            if "source_flow_px" in data
            else trend_step
        )
        displacement = uv[i, :, None, :2] - uv[i - 1, None, :, :2]
        mismatch = np.linalg.norm(displacement - guard_motion, axis=-1)
        allowed = mismatch[0, 0] + np.maximum(pixel_unit, VISIBLE_ERROR_PX)
        jump[np.any(mismatch > allowed, axis=-1)] = np.inf
        transition = scores[None, :] + jump
        back[i] = np.argmin(transition, axis=1)
        scores = cost[i] + transition[np.arange(len(scores)), back[i]]
    path = np.empty(n, dtype=int)
    path[-1] = np.argmin(scores)
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return candidates[np.arange(n), path]
