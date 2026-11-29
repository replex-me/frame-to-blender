"""Resolve ambiguous leg fits using explicitly observed shin centerlines."""

import numpy as np
from scipy.optimize import minimize

import anatomy as A
from direct_frame_pose import (
    CONTOUR_ERROR_PX,
    VISIBLE_ERROR_PX,
    centerline_offsets,
    image_region_edges,
    limb_cover_excess,
    sole_normal,
)
from knee_trajectory import joint_locked


LEG_CHAINS = ((4, 5, 6), (1, 2, 3))


def fit_shin(pose, slot, actor_ids, page, chain, foot, side, camera, observed, status, movement_limit):
    actor = int(actor_ids[slot])
    key = str(actor)
    hip, knee, ankle = chain
    changes = (knee, ankle, *foot)
    lines = page.get("limb_centerlines", {}).get(key, ())
    shins = [(np.asarray(line["xy"]), line["sigma_px"]) for line in lines
             if tuple(line["joints"]) == (knee, ankle)]
    if not shins or joint_locked(page, actor, knee, preserve_visible=True):
        return None
    ankle_fixed = any(joint_locked(page, actor, j, preserve_visible=True) for j in (ankle, *foot))
    ankle_fixed |= any(item["side"] == side for item in page.get("toe_outlines", {}).get(key, ()))
    if any(tuple(line["joints"]) == (hip, knee)
           for line in lines):
        return None

    body = pose[slot]
    base = body[[knee, ankle]]
    lengths = np.linalg.norm(np.diff(body[list(chain)], axis=0), axis=1)
    if not np.isfinite(body[list(changes)]).all() or np.any(lengths <= A.JOINT_RADIUS):
        return None
    origin, axes, focal, size = camera

    def camera_space(points):
        return (points - origin) @ axes

    def pixels(local):
        return local[:, [0, 2]] / np.maximum(local[:, 1:2], .05) * focal * size[0] * [1, -1] + size / 2

    def line_error(screen):
        return np.concatenate([
            np.linalg.norm(centerline_offsets(screen[0], screen[1], samples), axis=-1) / sigma
            for samples, sigma in shins
        ])

    base_screen = pixels(camera_space(base))
    start_error = line_error(base_screen)
    if np.max(start_error) <= 1:
        return None
    foot_offsets = body[list(foot)] - base[1]
    up = sole_normal(body, foot)
    if np.linalg.norm(up) < .9:
        return None

    measured = status[list(changes)] > 0
    target = observed[list(changes)][measured]
    sigmas = np.where(status[list(changes)][measured] == 1, VISIBLE_ERROR_PX, CONTOUR_ERROR_PX)
    regions = []
    for field in ("occlusions", "landmark_bounds"):
        for region in page.get(field, {}).get(key, ()):
            indices = [changes.index(j) for j in region["joints"] if j in changes]
            if not indices:
                continue
            if "by" in region or "by_head" in region:
                return None
            cover = None
            if "by_limb" in region:
                owner, first, last = region["by_limb"]
                cover = camera_space(pose[list(actor_ids).index(owner), [first, last]])
                cover = (*cover, A.LIMB_RADIUS.get((first, last), A.JOINT_RADIUS))
            regions.append((indices, *image_region_edges(region, size), cover))

    def place(params):
        knees = params[:3]
        ankle_xy = base[1, :2] if ankle_fixed else params[3:]
        end = np.r_[ankle_xy, base[1, 2]]
        return np.vstack((knees, end, end + foot_offsets))

    def errors(local, screen):
        measurements = np.linalg.norm(screen[measured] - target, axis=-1)
        outlines = []
        for indices, normal, offset, cover in regions:
            outlines.append(np.maximum(offset - screen[indices] @ normal.T, 0).ravel())
            if cover is not None:
                outlines.append(limb_cover_excess(local[indices], *cover))
        return measurements, np.concatenate(outlines) if outlines else np.empty(0)

    start = base.ravel()[:3 if ankle_fixed else 5]
    local = camera_space(place(start))
    screen = pixels(local)
    start_measured, max_outside = errors(local, screen)
    max_error = np.maximum(start_measured, sigmas)
    min_knee_height = min(base[0, 2], A.FLOOR_RADII[knee])
    movement_scale = lengths.mean() / 2

    def lengths_error(params):
        knees, end = place(params)[:2]
        return np.array([np.linalg.norm(knees - body[hip]), np.linalg.norm(end - knees)]) - lengths

    def limits(params):
        points = place(params)
        cam = camera_space(points)
        screen = pixels(cam)
        distance, outside = errors(cam, screen)
        shin = points[0] - points[1]
        return np.r_[
            max_error - distance + 1e-5,
            movement_limit - np.linalg.norm(screen[:2] - base_screen, axis=-1),
            max_outside - outside + 1e-5,
            shin @ up,
            points[0, 2] - min_knee_height,
            cam[:, 1] - .05,
        ]

    def loss(params):
        points = place(params)
        residual = line_error(pixels(camera_space(points)))
        return residual @ residual + np.sum(((points[:2] - base) / movement_scale)**2)

    result = minimize(
        loss, start, method="SLSQP",
        constraints=[{"type": "eq", "fun": lengths_error}, {"type": "ineq", "fun": limits}],
        options={"maxiter": 80, "ftol": 1e-8},
    )
    if not result.success or np.max(np.abs(lengths_error(result.x))) > 1e-6:
        return None
    if np.min(limits(result.x)) < -1e-6:
        return None
    new_points = place(result.x)
    new_pixels = pixels(camera_space(new_points))
    finish = line_error(new_pixels)
    if np.linalg.norm(start_error) - np.linalg.norm(finish) < 1 or np.any(finish > np.maximum(start_error, 1)):
        return None
    return changes, new_points, new_pixels


def connected_distance(active, cut):
    """Number of consecutive observed frames to the nearest end of a run."""
    before = np.zeros(len(active), dtype=int)
    after = before.copy()
    for i in np.flatnonzero(active):
        before[i] = 1 + (before[i - 1] if i and not cut[i] else 0)
    for i in np.flatnonzero(active)[::-1]:
        after[i] = 1 + (after[i + 1] if i + 1 < len(active) and not cut[i + 1] else 0)
    return np.minimum(before, after)


def correct_lower_body(data, pages):
    """Return new positions and projections, using only the supplied observations.

    Pages must follow motion-array order. Preserve each hip, all torso joints,
    bone lengths, shoe shape and height, and the positions of declared contacts.
    """
    source = data["xyz"]
    if len(source) != len(pages):
        raise ValueError("Expected one observation page for each reconstructed frame")
    xyz = source.copy()
    baseline = data["projected_px"]
    projected = baseline.copy()
    actors = np.asarray(data["actor_ids"])
    cut = np.zeros(len(pages), dtype=bool)
    cut[np.asarray(data["cuts"], dtype=int)] = True
    for slot, actor in enumerate(actors):
        for chain, foot, side in zip(LEG_CHAINS, A.FEET, ("left", "right")):
            sigma = np.zeros(len(pages))
            for i, page in enumerate(pages):
                if page.get("interpolated"):
                    continue
                lines = page.get("limb_centerlines", {}).get(str(actor), ())
                sigma[i] = max(
                    (line["sigma_px"] for line in lines if tuple(line["joints"]) == chain[1:]),
                    default=0,
                )
            active = sigma > 0
            if not active.any():
                continue
            # Make transitions gradual without propagating a correction into
            # frames that supply no shin evidence. Cap the change in projected
            # correction (rather than limiting how quickly the dancer can move).
            movement = sigma * connected_distance(active, cut)
            pending = active.copy()
            joint_pair = list(chain[1:])
            changed = (*joint_pair, *foot)
            while pending.any():
                for i in np.flatnonzero(pending):
                    camera = (data["camera_origin"][i], data["camera_axes"][i],
                              data["focal"][i], data["size"])
                    result = fit_shin(
                        source[i].astype(float), slot, actors, pages[i], chain, foot, side, camera,
                        data["observed_px"][i, slot], data["status"][i, slot], movement[i],
                    )
                    if result is None:
                        xyz[i, slot, changed] = source[i, slot, changed]
                        projected[i, slot, changed] = baseline[i, slot, changed]
                    else:
                        indices, points, pixels = result
                        xyz[i, slot, indices] = points
                        projected[i, slot, indices] = pixels
                offset = projected[:, slot, joint_pair] - baseline[:, slot, joint_pair]
                jumps = np.max(np.linalg.norm(np.diff(offset, axis=0), axis=-1), axis=1)
                discontinuous = (
                    (jumps > 2 * np.maximum(sigma[1:], sigma[:-1]) + 1e-3) & ~cut[1:]
                )
                # Two one-sigma caps bound the change across the edge by
                # triangle inequality, even if one side cannot be corrected.
                bad = np.r_[False, discontinuous] | np.r_[discontinuous, False]
                pending = bad & (movement > sigma)
                movement[pending] = sigma[pending]
    return dict(data, xyz=xyz, projected_px=projected)
