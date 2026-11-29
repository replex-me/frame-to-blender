"""Fit an observed airborne leg across time while retaining its articulated lengths."""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import eye, diags, kron, vstack
from scipy.spatial.transform import Rotation

import anatomy
from stage_camera import observed_floor
from direct_frame_pose import CONTOUR_ERROR_PX, VISIBLE_ERROR_PX, image_region_edges, limb_ray_site, reversed_knee
from knee_trajectory import interacts_with_leg


def airborne_leg(data, pages, slot, hip, knee, ankle, foot, start, stop, timescale):
    """Solve one uninterrupted airborne interval. Neighbouring stance poses stay fixed."""
    n = len(pages)
    cuts = set(data["cuts"])
    left, right = start, stop
    while left > 0 and start-left < 2 and left not in cuts and data["span"][left-1, slot] >= 0:
        left -= 1
    while right < n and right-stop < 2 and right not in cuts and data["span"][right, slot] >= 0:
        right += 1
    frames = np.arange(left, right)
    inner = slice(start-left, stop-left)
    count = len(frames)
    ids = [knee, ankle, *foot]
    pose = data["xyz"][frames, slot].astype(float)
    seed = pose[:, ids]
    floor_known = np.array([observed_floor(pages[f]) for f in frames])[:, None]
    axes, origin = data["camera_axes"][frames], data["camera_origin"][frames]
    scale = data["focal"][frames, None, None] * data["size"][0]
    visible = data["status"][frames, slot][:, ids]
    obs = np.nan_to_num(data["observed_px"][frames, slot][:, ids])
    screen_weight = np.where(visible == 1, 1/VISIBLE_ERROR_PX,
                             np.where(visible == 2, 1/CONTOUR_ERROR_PX, 0.))
    rays = seed-origin[:, None]
    rays /= np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-9)
    actors = data["actor_ids"].tolist()
    who = str(actors[slot])
    masks = []
    for k, f in enumerate(frames):
        bounds = pages[f].get("landmark_bounds", {}).get(who, [])
        for region in [*pages[f].get("occlusions", {}).get(who, []), *bounds]:
            normals, offsets = image_region_edges(region, data["size"])
            for joint in set(region["joints"]).intersection(ids):
                ji = ids.index(joint)
                if visible[k, ji] and region not in bounds:
                    continue
                depth_limit = None
                if "by_limb" in region:
                    owner, p0, p1 = region["by_limb"]
                    radius = anatomy.LIMB_RADIUS.get((p0, p1))
                    if radius is not None and not (owner == actors[slot] and knee in (p0, p1)):
                        limb = data["xyz"][f, actors.index(owner), [p0, p1]]
                        limb_cam = (limb-origin[k]) @ axes[k]
                        ray = rays[k, ji] @ axes[k]
                        hit = limb_ray_site(*limb_cam, radius, ray, True)
                        if hit is not None:
                            t, offset = hit
                            depth_limit = (1-t)*limb_cam[0, 1]+t*limb_cam[1, 1]+offset
                masks.append((k, ji, normals, offsets, depth_limit))
    prior_weight = 1 / np.linalg.norm(pose[:, ankle] - pose[:, knee], axis=1)
    forward = pose[:, anatomy.PELVIS] - pose[:, 0]
    forward /= np.maximum(np.linalg.norm(forward, axis=-1, keepdims=True), 1e-8)
    # A bent human leg has finite acceleration. Scale second differences by
    # sample rate and favour the source pixels where motion can be observed.
    accel_weight = (float(data["fps"]) * timescale)**2 / .065

    def positions(params):
        result = seed.copy()
        rot = Rotation.from_rotvec(params.reshape(-1, 3)).as_matrix().reshape(-1, 3, 3, 3)
        p = pose[inner]
        kn = p[:, hip] + (rot[:, 0] @ (p[:, knee]-p[:, hip])[..., None])[..., 0]
        an = kn + (rot[:, 1] @ (p[:, ankle]-p[:, knee])[..., None])[..., 0]
        shoe = an[:, None] + (p[:, list(foot)]-p[:, ankle, None]) @ rot[:, 2].transpose(0, 2, 1)
        result[inner] = np.concatenate((kn[:, None], an[:, None], shoe), axis=1)
        return result

    def camera(points):
        cam = (points-origin[:, None]) @ axes
        uv = cam[..., [0, 2]] / np.maximum(cam[..., 1:2], .05) * scale * [1, -1] + data["size"]/2
        return uv, cam

    def residual(params):
        points = positions(params)
        xy, cam = camera(points)
        delta = points-seed
        # Each frame contributes the same fixed number of local residuals,
        # including padding frames used only as boundary conditions.
        clearance = points[:, :, 2] - anatomy.FLOOR_RADII[ids]
        ground = np.where(floor_known, anatomy.floor_penetration(clearance),
                          np.minimum(points[:, :, 2], 0) * 220)
        ground[:, :2] *= floor_known
        local = np.concatenate((((xy-obs)*screen_weight[..., None]).reshape(count, -1),
                                (delta*prior_weight[:, None, None]).reshape(count, -1),
                                ground,
                                reversed_knee(pose[:, hip], points[:, 0], points[:, 1],
                                              forward)[:, None]), axis=1)
        acc = np.diff(points-pose[:, hip, None], n=2, axis=0)
        along = np.sum(acc*rays[1:-1], axis=-1, keepdims=True)*rays[1:-1]
        # Keep visible sharp kicks. Their along-ray acceleration is unmeasured.
        across = np.where(visible[1:-1, :, None], .25, 1.)*(acc-along)
        parts = [local.ravel(), ((along+across)*accel_weight).ravel(), params*.5]
        for k, j, normals, offsets, depth in masks:
            parts.append(np.minimum(xy[k, j] @ normals.T-offsets, 0))
            if depth is not None:
                parts.append([max(0., depth+anatomy.JOINT_RADIUS-cam[k,j,1])*180])
        return np.concatenate(parts)

    # Colouring groups independent frames in the numerical Jacobian.
    local_width = len(ids)*5 + len(foot) + 3
    local_pattern = kron(eye(count), np.ones((local_width, 9)), format="csr")
    neighbours = diags([np.ones(count-2)]*3, [0, 1, 2], shape=(count-2, count))
    continuous = kron(neighbours, np.ones((len(ids)*3, 9)), format="csr")
    columns = slice(9*(start-left), 9*(stop-left))
    patterns = [local_pattern[:, columns], continuous[:, columns], eye((stop-start)*9)]
    if masks:
        per_frame = eye(count, format="csr")
        for k, _, normals, _, depth in masks:
            mask = kron(per_frame.getrow(k), np.ones((len(normals)+int(depth is not None), 9)), format="csr")
            patterns.append(mask[:, columns])
    jacobian = vstack(patterns, format="csr")
    params = least_squares(residual, np.zeros((stop-start)*9), jac_sparsity=jacobian,
                           x_scale="jac", max_nfev=65, ftol=1e-5).x
    solved = positions(params)
    return solved[inner], camera(solved)[0][inner]


def fit_airborne_legs(data, pages, first, timescale):
    """Use explicit source evidence of flight, with continuity strictly within each shot."""
    if not any(row.get("airborne") for row in pages[first:]):
        return data
    xyz, projected = data["xyz"].copy(), data["projected_px"].copy()
    cuts = set(data["cuts"])
    for slot, actor in enumerate(data["actor_ids"]):
        for (hip, knee, ankle), foot in zip(((4, 5, 6), (1, 2, 3)), anatomy.FEET):
            active = np.zeros(len(pages), dtype=bool)
            for i in range(first, len(pages)):
                page = pages[i]
                hidden_ground = page.get("airborne", {}).get(str(actor), [])
                grounded = page.get("floor_contacts", {}).get(str(actor), [])
                active[i] = (data["span"][i, slot] >= 0 and set(foot).issubset(hidden_ground)
                             and not set(foot).intersection(grounded)
                             and not interacts_with_leg(page, actor, knee))
            splits = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
            for begin, end in splits:
                boundaries = sorted([begin, *(i for i in cuts if begin < i < end), end])
                for start, stop in zip(boundaries, boundaries[1:]):
                    if stop-start < 3:
                        continue
                    points, pixels = airborne_leg(data, pages, slot, hip, knee, ankle, foot,
                                                   start, stop, timescale)
                    ids = [knee, ankle, *foot]
                    xyz[start:stop, slot][:, ids] = points
                    projected[start:stop, slot][:, ids] = pixels
    return dict(data, xyz=xyz, projected_px=projected)
