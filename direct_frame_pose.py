"""Fit and export one articulated pose per individually annotated source page."""

import argparse
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

import anatomy as A
import body_surface
import stage_camera
import stage_vertical
CHAINS = (
    (11, 12, 13, A.PALMS[0]),
    (14, 15, 16, A.PALMS[1]),
    (4, 5, 6, A.FEET[0]),
    (1, 2, 3, A.FEET[1]),
)

VISIBLE_ERROR_PX = 5.0
CONTOUR_ERROR_PX = 17.0
KNEE_REVERSE_MARGIN = .015
KNEE_REVERSE_WEIGHT = 110.0


def body_template(sequence):
    """One set of body dimensions per dancer for every source page."""
    rest = A.REST.copy()
    for start, mid, end, surface in CHAINS:
        for parent, child, descendants in (
            (start, mid, [mid, end, *surface]),
            (mid, end, [end, *surface]),
        ):
            length = np.nanmedian(
                np.linalg.norm(sequence[:, child] - sequence[:, parent], axis=1)
            )
            v = rest[child] - rest[parent]
            rest[descendants] += v * (length / np.linalg.norm(v) - 1)
    return rest


def size_collar(rest, pages, actor, reference, camera):
    """Calibrate the marked collar and ear heights in the performer's template."""
    neck_above, ear_above = {11: [], 14: []}, []
    for i, row in enumerate(pages):
        marks = row["actors"].get(str(actor), {})
        neck = marks.get("9")
        if neck is None or not np.isfinite(reference[i, 0]).all():
            continue
        axes = camera["camera_axes"][i]
        vertical = axes[2, 2]
        depth = (reference[i, 0] - camera["camera_origin"][i]) @ axes[:, 1]
        if depth <= 0 or vertical < .7:
            continue
        metres_per_pixel = depth / (camera["focal"][i] * camera["size"][0] * vertical)
        for j, samples in neck_above.items():
            shoulder = marks.get(str(j))
            if shoulder is not None:
                samples.append((shoulder[1] - neck[1]) * metres_per_pixel)
        ears = [marks[str(j)][1] for j in A.EARS if str(j) in marks]
        if ears:
            ear_above.append((neck[1] - np.mean(ears)) * metres_per_pixel)
    # The projected height of a single shoulder depends on the shoulder lift.
    # Use both side medians when available. Keep the measured collar between
    # the level of the clavicles and the original neck landmark.
    levels = [np.median(values) for values in neck_above.values() if len(values) >= 8]
    if not levels or len(ear_above) < 8:
        return rest
    rest = rest.copy()
    neck_height = np.clip(np.mean(levels), .01, rest[9, 2] - rest[8, 2])
    rest[9, 2] = rest[8, 2] + neck_height
    head = [10, *A.EARS, A.NOSE]
    delta = rest[9, 2] + np.median(ear_above) - np.mean(rest[A.EARS, 2])
    rest[head, 2] += delta
    return rest


def support_observations(pages, actor, camera):
    """Yield a camera ray to the stance foot and the projected torso vector."""
    size = camera["size"]
    for i, row in enumerate(pages):
        marks = row["actors"].get(str(actor), {})
        contacts = row.get("floor_contacts", {}).get(str(actor), [])
        foot = [marks[str(j)][:2] for j in contacts if str(j) in marks]
        if not foot or "0" not in marks or "9" not in marks:
            continue
        focal = camera["focal"][i] * size[0]
        u, v = (np.mean(foot, axis=0) - size / 2) / focal
        dx, dy = np.subtract(marks["9"][:2], marks["0"][:2]) / focal
        yield i, np.array([u, 1.0, -v]), np.array([dx, 0.0, -dy])


def size_torso_from_support(rest, pages, actor, camera):
    """Estimate a fixed pelvis-to-collar scale using the observed stage contacts."""
    heights = []
    for i, foot_ray, torso in support_observations(pages, actor, camera):
        axes = camera["camera_axes"][i]
        ray = axes @ foot_ray
        origin_z = camera["camera_origin"][i, 2]
        if origin_z <= 0 or ray[2] >= 0:
            continue
        depth = -origin_z / ray[2]
        # At the support foot's depth a projected difference is a vector in
        # the camera's image plane. World vertical excludes apparent roll.
        height = depth * (axes[2] @ torso)
        if height > 0:
            heights.append(height)
    if len(heights) < 8:
        return rest
    scaled = rest.copy()
    factor = np.median(heights) / (rest[9, 2] - rest[0, 2])
    for j in [A.WAIST, 7, A.STERNUM, 8, *A.CLAV, *A.RIB, A.CHEST, 9, 11, 14]:
        scaled[j, 2] = rest[0, 2] + factor * (rest[j, 2] - rest[0, 2])
    for root, descendants in (
        (9, [10, *A.EARS, A.NOSE]),
        (11, [12, 13, *A.PALMS[0]]),
        (14, [15, 16, *A.PALMS[1]]),
    ):
        scaled[descendants, 2] += scaled[root, 2] - rest[root, 2]
    return scaled


def balance_trunk_and_legs(rest, pages, actor):
    """Match the observed trunk-to-leg ratio without rescaling the camera reference shin."""
    shares = []
    for row in pages:
        who = str(actor)
        if row.get("interpolated"):
            continue
        marks = row["actors"].get(who, {})
        excluded = {str(j) for field in ("machine_proposals", "interpolated_landmarks")
                    for j in row.get(field, {}).get(who, ())}
        points = {int(j): np.asarray(p[:2]) for j, p in marks.items() if j not in excluded}
        if not {0, 9} <= points.keys():
            continue
        trunk = points[0] - points[9]
        trunk_length = np.linalg.norm(trunk)
        if trunk_length < 1 or trunk[1] < .95 * trunk_length:
            continue
        legs = []
        for hip, knee, ankle in ((1, 2, 3), (4, 5, 6)):
            if not {hip, knee, ankle} <= points.keys():
                continue
            thigh = points[knee] - points[hip]
            shin = points[ankle] - points[knee]
            axis = points[ankle] - points[hip]
            length = np.linalg.norm(axis)
            if (min(thigh[1], shin[1]) > 0 and axis[1] >= .95 * length and
                    thigh @ shin >= .95 * np.linalg.norm(thigh) * np.linalg.norm(shin)):
                legs.append(length)
        if legs:
            # The more extended visible leg is less shortened by projection.
            length = max(legs)
            shares.append(length / (length + trunk_length))
    if len(shares) < 8:
        return rest
    leg_height = rest[0, 2] - np.mean(rest[[3, 6], 2])
    trunk_height = rest[9, 2] - rest[0, 2]
    share = np.median(shares)
    # The supported shin sets the metric scale of the stage camera. Keep that
    # reference fixed when sizing the torso from the independently read ratio.
    target_trunk = leg_height * (1 - share) / share
    result = rest.copy()
    trunk = [A.WAIST, 7, A.STERNUM, 8, *A.CLAV, *A.RIB, A.CHEST, 9, 11, 14]
    result[trunk, 2] = rest[0, 2] + (rest[trunk, 2] - rest[0, 2]) * (target_trunk / trunk_height)
    for root, ends in ((9, [10, *A.EARS, A.NOSE]), (11, [12, 13, *A.PALMS[0]]),
                       (14, [15, 16, *A.PALMS[1]])):
        result[ends] += result[root] - rest[root]
    return result


def stage_basis(pages, frames, cuts, camera, templates, video, preceding):
    """Use the same change of world coordinates for every frame within a shot."""
    count = len(frames)
    rotations = np.tile(np.eye(3), (count, 1, 1))
    offsets = np.zeros(count)
    starts = np.unique(np.r_[0, np.flatnonzero(np.isin(frames, cuts)), count])
    for first, end in zip(starts, starts[1:]):
        sl = slice(first, end)
        if first == 0 and frames[0] not in cuts and preceding is not None:
            rotations[sl], offsets[sl] = preceding
            continue
        if video is None:
            continue
        rows = pages[sl]
        axes = camera["camera_axes"][sl]
        up = stage_vertical.orientation(
            video, rows, axes, camera["focal"][sl], camera["size"], float(camera["fps"])
        )
        if up is None:
            continue
        local_camera = {
            k: camera[k][sl] for k in ("camera_axes", "camera_origin", "focal")
        }
        local_camera["size"] = camera["size"]
        heights = []
        for actor, rest in templates.items():
            torso_length = np.linalg.norm(rest[9] - rest[0])
            for i, foot, torso in support_observations(rows, actor, local_camera):
                projected = np.linalg.norm(torso)
                if torso[2] <= 0 or projected == 0:
                    continue
                stance = local_camera["camera_origin"][i] + (axes[i] @ foot) * (
                    torso_length / projected
                )
                heights.append(up @ stance)
        if len(heights) >= 8:
            rotations[sl] = Rotation.align_vectors([[0.0, 0.0, 1.0]], [up])[
                0
            ].as_matrix()
            offsets[sl] = np.median(heights)
    return rotations, offsets


DIRECTIONS = {
    "right": 90,
    "right-away": 125,
    "left-away": -122,
    "left": -90,
    "left-towards": -64,
    "front": 0,
    "back": 180,
}


def angle(value):
    return DIRECTIONS[value] if isinstance(value, str) else float(value)


def facing_basis(axes, facing):
    up = np.array([0.0, 0.0, 1.0])
    right = axes[:, 0].astype(float).copy()
    right[2] = 0.0
    right /= np.linalg.norm(right)
    forward = np.cross(up, right)
    return (
        np.column_stack((right, forward, up))
        @ Rotation.from_euler("z", angle(facing), degrees=True).as_matrix()
    )


def initial_pose(rest, ref, axes, facing, prev, head_facing=None):
    """Use the observed facing for the body and use the old rig only to start the limbs."""
    body = facing_basis(axes, facing)
    pose = rest @ body.T + ref[0]
    if head_facing is not None:
        head = [10, *A.EARS, A.NOSE]
        turn = Rotation.from_euler("z", angle(head_facing) - angle(facing), degrees=True)
        pose[head] = pose[9] + turn.apply(pose[head] - pose[9])
    for start, mid, end, surface in CHAINS:
        for parent, child in ((start, mid), (mid, end)):
            vec = ref[child] - ref[parent]
            if prev is not None:
                vec = 0.65 * (prev[child] - prev[parent]) + 0.35 * vec
            if np.linalg.norm(vec) < 1e-6:
                vec = (rest[child] - rest[parent]) @ body.T
            pose[child] = pose[parent] + vec * np.linalg.norm(
                rest[child] - rest[parent]
            ) / np.linalg.norm(vec)
        surf = list(surface)
        raw_offsets = (rest[surf] - rest[end]) @ body.T
        if prev is not None:
            raw_offsets = prev[surf] - prev[end]
        elif start in (11, 14):
            neutral = (rest[end] - rest[mid]) @ body.T
            direction = pose[end] - pose[mid]
            align = Rotation.align_vectors(
                [direction / np.linalg.norm(direction)],
                [neutral / np.linalg.norm(neutral)],
            )[0]
            raw_offsets = align.apply(raw_offsets)
        pose[surf] = pose[end] + raw_offsets
    return pose


# Translation, pelvis, twelve limb rotations, upper neck, chest, lower neck and skull.
PARAMETERS = 54
UPPER_BODY = [7, 8, 9, 10, 11, 14, A.STERNUM, *A.CLAV, *A.RIB, A.CHEST]


def articulate(base, params):
    """Articulation at the waist allows the shoulders to tilt without lifting a hip."""
    rot = Rotation.from_rotvec(params[:, 3:].reshape(-1, 3)).as_matrix()
    rot = rot.reshape(len(params), -1, 3, 3)
    root = base[0]
    pose = (base - root) @ rot[:, 0].transpose(0, 2, 1) + root + params[:, None, :3]
    waist = pose[:, A.WAIST, None].copy()
    pose[:, UPPER_BODY] = waist + (pose[:, UPPER_BODY] - waist) @ rot[:, 14].transpose(
        0, 2, 1
    )
    pose[:, 9] = pose[:, 8] + (rot[:, 15] @ (pose[:, 9] - pose[:, 8])[..., None])[..., 0]
    for i, (start, mid, end, surface) in enumerate(CHAINS):
        upper = rot[:, 1 + i * 3]
        lower = rot[:, 2 + i * 3]
        distal = rot[:, 3 + i * 3]
        pose[:, mid] = pose[:, start] + upper @ (base[mid] - base[start])
        pose[:, end] = pose[:, mid] + lower @ (base[end] - base[mid])
        pose[:, surface] = pose[:, end, None] + (
            base[list(surface)] - base[end]
        ) @ distal.transpose(0, 2, 1)
    head = [10, *A.EARS, A.NOSE]
    pose[:, head] = pose[:, 9, None] + (base[head] - base[9]) @ rot[:, 13].transpose(
        0, 2, 1
    )
    face = [*A.EARS, A.NOSE]
    center = pose[:, 10:11]
    pose[:, face] = center + (pose[:, face] - center) @ rot[:, 16].transpose(0, 2, 1)
    return pose


def occlusion_edges(polygon):
    points = np.asarray(polygon, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("가림 영역에는 세 개 이상의 윤곽 좌표가 필요합니다.")
    edges = np.roll(points, -1, axis=0) - points
    normals = np.stack((-edges[:, 1], edges[:, 0]), axis=1)
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths == 0):
        raise ValueError("가림 윤곽에 같은 꼭짓점이 연속으로 있습니다.")
    normals /= lengths[:, None]
    if np.sum(normals * (points.mean(axis=0) - points)) < 0:
        normals *= -1
    offsets = np.sum(points * normals, axis=1)
    if np.min(points @ normals.T - offsets) < -1e-6 or np.linalg.matrix_rank(edges) < 2:
        raise ValueError("가림 영역은 화면에서 볼록한 윤곽이어야 합니다.")
    return normals, offsets


def centerline_offsets(start, end, samples):
    """Image offsets from visible shaft samples to the closest point on a finite bone."""
    segment = end - start
    offset = samples - start[..., None, :]
    length_sq = np.maximum(np.sum(segment**2, axis=-1), 1e-8)
    fraction = np.sum(offset * segment[..., None, :], axis=-1) / length_sq[..., None]
    return offset - np.clip(fraction, 0., 1.)[..., None] * segment[..., None, :]


def toe_outline_offset(edge, point, outward):
    """Match a visible toe tip without choosing which anatomical corner is visible."""
    delta = centerline_offsets(edge[..., 0, :], edge[..., 1, :], point[None, :])[..., 0, :]
    # The point can lie between the corners in projection, but neither corner
    # can extend beyond the observed outer tangent.
    outside = np.maximum(0., np.max((edge - point) @ outward, axis=-1))
    return np.concatenate((delta, outside[..., None]), axis=-1)


def image_region_edges(region, size):
    """Half-plane distances in units of contour or sensor-edge uncertainty."""
    if "beyond_edge" not in region:
        normals, offsets = occlusion_edges(region["polygon"])
        return normals / 4, offsets / 4
    # A manually traced outline has several pixels of uncertainty. The sensor
    # boundary is known to the pixel and says nothing about the far endpoint.
    width, height = size
    normal, offset = {
        "left": ((-1, 0), 0),
        "right": ((1, 0), width),
        "top": ((0, -1), 0),
        "bottom": ((0, 1), height),
    }[region["beyond_edge"]]
    return np.array([normal]), np.array([offset])


@lru_cache(maxsize=2)
def sole_winding(foot):
    heel, _, big_toe, little_toe = foot
    return np.sign(np.cross(A.REST[big_toe] - A.REST[heel], A.REST[little_toe] - A.REST[heel])[2])


def sole_normal(pose, foot):
    heel, _, big_toe, little_toe = foot
    normal = np.cross(pose[..., big_toe, :] - pose[..., heel, :],
                      pose[..., little_toe, :] - pose[..., heel, :])
    return normal * sole_winding(foot) / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-10)


def shin_sole_excess(shin, sole_up, foot_length, planted):
    """Soft preference for observed shank inclinations, invariant to the camera or floor frame."""
    length = np.linalg.norm(shin, axis=-1)
    along = np.sum(shin * sole_up, axis=-1)
    across = np.linalg.norm(shin - along[..., None] * sole_up, axis=-1)
    # Two independent marker-capture takes (CMU 20_01/02, both dancers) had a
    # 99.9th percentile of 37.32 degrees. Allow for both ends of the shoe
    # being digitized to joint-radius precision before charging any cost.
    limit = np.deg2rad(37.32) + np.arctan2(2*A.JOINT_RADIUS, foot_length)
    angle_excess = np.maximum(0, np.arctan2(across, along) - limit)
    lever = np.where(planted, length, np.minimum(length, foot_length))
    return lever * angle_excess / A.JOINT_RADIUS


def sole_triangle(foot, xy, status):
    ids = [foot[0], foot[2], foot[3]]
    if not np.all(status[ids]):
        return None
    points = xy[ids]
    edge = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    sigmas = np.where(status[ids] == 1, VISIBLE_ERROR_PX, CONTOUR_ERROR_PX)
    error = np.linalg.norm(edge * sigmas[:, None])
    area = np.linalg.det(points[1:] - points[0])
    if abs(area) <= error:
        return None
    return ids, area, error


def orient_digitized_soles(base, xy, status, axes, origin, focal, size):
    """Initialize both rigid tilts consistent with the visible heel and both toe edges."""
    camera = np.column_stack([axes[:, 0], -axes[:, 2], axes[:, 1]])
    for ankle, foot in zip((6, 3), A.FEET):
        obs = sole_triangle(foot, xy, status)
        if obs is None:
            continue
        ids, _, _ = obs
        triangle = base[ids] - base[ids[0]]
        forward = triangle[1:].mean(axis=0)
        up = sole_normal(base, foot)
        if np.linalg.norm(forward) < 1e-8 or np.linalg.norm(up) < .5:
            continue
        forward /= np.linalg.norm(forward)
        basis = np.column_stack([forward, np.cross(up, forward), up])
        plane = triangle[1:] @ basis[:, :2]
        transform = np.linalg.solve(plane, xy[ids[1:]] - xy[ids[0]]).T
        left, values, right = np.linalg.svd(transform)
        ratio = np.clip(values[1] / values[0], 0., 1.)
        flat = (left * [1., ratio]) @ right
        depth = np.sqrt(1-ratio**2) * right[1]
        best = base[list(foot)].copy()
        rotations = [np.eye(3)]
        for sign in (1., -1.):
            x, y = (camera @ np.vstack([flat, sign*depth])).T
            rotations.append(np.column_stack([x, y, np.cross(x, y)]) @ basis.T)
        offsets = best - base[ankle]
        use = [ankle, *ids] if status[ankle] else ids
        target = xy[use] - xy[use].mean(axis=0)
        sigmas = np.where(status[use] == 1, VISIBLE_ERROR_PX, CONTOUR_ERROR_PX)
        score = np.inf
        for turn in rotations:
            points = base[ankle] + offsets @ turn.T
            world = np.array([base[ankle] if j == ankle else points[foot.index(j)] for j in use])
            local = (world - origin) @ camera
            image = local[:, :2] / np.maximum(local[:, 2:3], .05) * focal * size[0]
            residual = (image - image.mean(axis=0) - target) / sigmas[:, None]
            cost = np.sum(residual**2)
            if cost < score:
                best, score = points, cost
        base[list(foot)] = best
    return base


def occluded_paths(pages, cuts, fitted_spines=None):
    """Soft image-space paths between seen endpoints, in a moving torso frame."""
    guesses = [{} for _ in pages]
    actors = {actor for page in pages for actor in page.get("occlusions", {})}
    for actor in actors:
        anchors = {}
        pending = {}
        for i, page in enumerate(pages):
            marks = page["actors"].get(actor, {})
            if page["frame"] in cuts or not marks:
                anchors.clear()
                pending.clear()
            root, neck = marks.get("0"), marks.get("9")
            if fitted_spines is not None and actor in fitted_spines:
                fitted = fitted_spines[actor][i]
                if root is None and np.isfinite(fitted[0]).all():
                    root = fitted[0]
                if neck is None and np.isfinite(fitted[1]).all():
                    neck = fitted[1]
            if root is None or neck is None:
                anchors.clear()
                pending.clear()
                continue
            center = complex(*root[:2])
            axis = complex(*neck[:2]) - center
            if abs(axis) < 1:
                anchors.clear()
                pending.clear()
                continue
            hidden = {
                j
                for r in page.get("occlusions", {}).get(actor, [])
                if "beyond_edge" not in r
                for j in r["joints"]
            }
            for j in list(pending):
                if j not in hidden and str(j) not in marks:
                    pending.pop(j)
            for j in hidden:
                if j in anchors:
                    pending.setdefault(j, []).append((i, center, axis))
            for name, (x, y, status) in marks.items():
                j = int(name)
                if status != "visible":
                    pending.pop(j, None)
                    anchors.pop(j, None)
                    continue
                local = (complex(x, y) - center) / axis
                if j in pending and j in anchors:
                    start, first = anchors[j]
                    for k, body, spine in pending.pop(j):
                        t = (k - start) / (i - start)
                        # Ease acceleration when a hand leaves and returns to view.
                        t = t * t * (3 - 2 * t)
                        xy = body + spine * ((1 - t) * first + t * local)
                        guesses[k].setdefault(actor, []).append((j, [xy.real, xy.imag]))
                anchors[j] = (i, local)
            for j in list(anchors):
                if j not in hidden and str(j) not in marks:
                    anchors.pop(j)
    return guesses


def reversed_knee(hip, knee, ankle, forward):
    axis = ankle - hip
    axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-8)
    thigh = knee - hip
    bend = thigh - np.sum(thigh*axis, axis=-1, keepdims=True)*axis
    return np.minimum(0, np.sum(bend*forward, axis=-1) + KNEE_REVERSE_MARGIN) * KNEE_REVERSE_WEIGHT


def torso_frame(side, up):
    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)

    up = unit(up)
    front = unit(np.cross(side, up))
    return np.stack((np.cross(up, front), front, up), axis=-1)


def rib_frame(poses):
    return torso_frame(poses[..., 11, :] - poses[..., 14, :],
                      poses[..., 8, :] - poses[..., A.WAIST, :])


def pelvis_frame(poses):
    return torso_frame(poses[..., 4, :] - poses[..., 1, :],
                      poses[..., A.WAIST, :] - poses[..., 0, :])


def torso_alignment(poses):
    """Express the pelvic side and up axes in the rib cage's moving frame."""
    pelvis = pelvis_frame(poses)
    return pelvis[..., [0, 2]].swapaxes(-1, -2) @ rib_frame(poses)


def upright_torso_excess(poses):
    """Allow ordinary sway while penalizing marked trunks that bend deeply."""
    trunk = poses[..., 8, :] - poses[..., 0, :]
    length = np.maximum(np.linalg.norm(trunk, axis=-1), 1e-8)
    rise = trunk[..., 2] / length
    spread = np.linalg.norm(trunk[..., :2], axis=-1) / length
    return np.stack((
        np.maximum(0., spread - np.sin(np.deg2rad(15.))),
        np.maximum(0., -rise),
    ), axis=-1)


def torso_order_excess(front, rear, view_axis):
    """Compare the chest and waist depths without ordering the limbs."""
    crossing = (front[..., [8, A.WAIST], :] - rear[..., [8, A.WAIST], :]) @ view_axis
    return np.maximum(0., crossing + 2 * A.JOINT_RADIUS)


def partial_limb_residual(projected, depths, edge, inward, radius_focal):
    """Match a visible strip of skin without assigning either tip to a joint."""
    start = projected[:, :1]
    shaft = projected[:, 1:] - start
    squared_length = np.maximum(np.sum(shaft * shaft, axis=-1, keepdims=True), 1e-8)

    def along(points):
        return np.clip(np.sum((points - start) * shaft, axis=-1, keepdims=True) / squared_length, 0, 1)

    mix = along(edge)
    inv_depth = (1 - mix) / depths[:, :1, None] + mix / depths[:, 1:, None]
    target = edge + inward * radius_focal * inv_depth
    return start + along(target) * shaft - target


def skull_support(poses):
    """Measure skull extension relative to the neck during upright or inverted movement."""
    neck = poses[:, 9] - poses[:, 8]
    neck /= np.maximum(np.linalg.norm(neck, axis=1, keepdims=True), 1e-8)
    head = poses[:, 10] - poses[:, 9]
    return np.minimum(0, np.sum(head * neck, axis=1))


def skull_base_offset(poses):
    """Displacement of the underside of the skull from the upper neck axis."""
    center = poses[:, 10]
    up = center - poses[:, A.EARS].mean(axis=1)
    neck = center - poses[:, 9]
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-8)
    neck /= np.maximum(np.linalg.norm(neck, axis=1, keepdims=True), 1e-8)
    return (neck - up) * A.HEAD_RADIUS


def pose_objective(
    base,
    axes,
    origin,
    focal,
    size,
    xy,
    statuses,
    previous=None,
    shoulder_slope=None,
    floor_contacts=(),
    occlusions=(),
    inferred_paths=(),
    facing=None,
    landmark_bounds=(),
    floor_surfaces=(),
    limb_contours=(),
    limb_centerlines=(),
    ear_axis=None,
    observed_floor=False,
    seated_support=None,
    toe_outlines=(),
    torso_upright=False,
):
    ids = np.flatnonzero(statuses)
    if not len(ids) and previous is None and not (occlusions or landmark_bounds):
        raise ValueError("처음 보이는 자세에는 관측점 또는 가림 영역이 필요합니다.")
    visible_error, contour_error = VISIBLE_ERROR_PX, CONTOUR_ERROR_PX
    scale = np.where(statuses[ids] == 1, visible_error, contour_error)
    ears = [j for j in A.EARS if statuses[j] and statuses[A.NOSE]]
    if ears:
        sigmas = np.where(statuses == 1, visible_error, contour_error)
        face_sigma = np.hypot(sigmas[ears], sigmas[A.NOSE])
    if ear_axis is not None:
        pinna = ear_axis["joint"]
        direction = np.subtract(ear_axis["top_xy"], ear_axis["lobe_xy"])
        pinna_length = np.linalg.norm(direction)
        axis_sigma = float(ear_axis["sigma_px"])
        if (pinna not in A.EARS or direction.shape != (2,) or not np.isfinite(pinna_length)
                or pinna_length <= 0 or not np.isfinite(axis_sigma) or axis_sigma <= 0):
            raise ValueError("보이는 한쪽 귀의 위끝과 귓불, 판독 오차가 필요합니다.")
    paired_shoulders = np.all(statuses[[11, 14]] > 0)
    if paired_shoulders:
        observed_span = xy[11] - xy[14]
        span_uncertainty = np.linalg.norm(
            np.where(statuses[[11, 14]] == 1, visible_error, contour_error)
        )
    head_observed = np.all(statuses[[9, 10]] > 0)
    if head_observed:
        head_vector = xy[10] - xy[9]
        head_uncertainty = np.linalg.norm(np.where(statuses[[9, 10]] == 1, visible_error, contour_error))
    masks = [
        (region["joints"], *image_region_edges(region, size))
        for region in (*occlusions, *landmark_bounds)
    ]
    supporting_feet = []
    ankle_frames = []
    sole_triangles = []
    segments = []
    centerlines = []
    toes = []
    for entry in toe_outlines:
        side = entry["side"]
        point = np.asarray(entry["xy"], dtype=float)
        inside = np.asarray(entry["inside_xy"], dtype=float)
        sigma = float(entry["sigma_px"])
        if (side not in ("left", "right") or point.shape != (2,) or inside.shape != (2,)
                or not np.isfinite([point, inside]).all() or np.array_equal(point, inside)
                or not np.isfinite(sigma) or sigma <= 0):
            raise ValueError("구두 좌우와 앞코 윤곽점, 안쪽 점, 양수인 판독 오차가 필요합니다.")
        outward = point - inside
        toes.append((list(A.FEET[int(side == "right")][2:]), point,
                     outward / np.linalg.norm(outward), sigma))
    for line in limb_centerlines:
        start, end = line["joints"]
        samples = np.asarray(line["xy"], dtype=float)
        sigma = float(line["sigma_px"])
        if ((start, end) not in A.LIMB_RADIUS or samples.shape != (2, 2)
                or not np.isfinite(samples).all() or not np.isfinite(sigma) or sigma <= 0):
            raise ValueError("팔다리 가운데를 따라 짚은 두 점과 양수인 화소 오차가 필요합니다.")
        centerlines.append((start, end, samples, sigma))
    for entry in limb_contours:
        edge = np.asarray(entry["edge_xy"], dtype=float)
        dx, dy = edge[1] - edge[0]
        normal = np.array([-dy, dx]) / max(np.hypot(dx, dy), 1e-8)
        side = np.dot(np.asarray(entry["inside_xy"]) - edge.mean(axis=0), normal)
        if side == 0:
            raise ValueError("팔다리 윤곽의 안쪽을 표시해야 합니다.")
        joints = tuple(entry["joints"])
        segments.append((list(joints), edge, normal * np.sign(side), A.LIMB_RADIUS[joints]))
    floor_points = [(entry["joint"], A.joint_surface_radius(entry["joint"]),
                     entry["state"], entry.get("xy"), entry.get("strength", 1.0))
                    for entry in floor_surfaces]
    seat_segment = None if not seated_support else seated_support.get("segment")
    if seat_segment is not None:
        seat_start, seat_end = np.asarray(seat_segment, dtype=float)
        seat_edge = seat_end - seat_start
        seat_length_sq = max(seat_edge @ seat_edge, 1e-8)
    for ankle, foot in zip((6, 3), A.FEET):
        triangle = sole_triangle(foot, xy, statuses)
        if triangle is not None:
            sole_triangles.append(triangle)
        foot_length = np.linalg.norm(base[foot[1]] - base[foot[0]])
        planted = foot[0] in floor_contacts and any(j in floor_contacts for j in foot[1:])
        ankle_frames.append((ankle, foot, foot_length, planted))
        if any(j in floor_contacts for j in foot):
            height = abs((base[ankle] - base[foot[0]]) @ sole_normal(base, foot))
            supporting_feet.append((ankle, foot, height))
    # Convert the mismatch in local axes to displacement at anatomical scale.
    # A rigid turn or whole-body lean leaves the relative directions unchanged.
    neutral_torso = torso_alignment(A.REST)
    torso_levers = np.array([np.linalg.norm(base[4] - base[1]) / 2,
                             np.linalg.norm(base[8] - base[A.WAIST])])
    torso_precision = torso_levers / A.JOINT_RADIUS
    previous_torso = torso_alignment(previous) if previous is not None else None
    num = PARAMETERS
    reg = np.r_[[1.5, 1.5, 1.5], np.full(num - 3, 1.4)]
    prior_depth = np.dot(base[0] - origin, axes[:, 1])
    if facing is not None:
        left_axis = facing_basis(axes, facing)[:2, 0]
        angular_scale = focal * size[0] / (max(prior_depth, .05) * contour_error)

    def pixels(poses):
        cam = (poses - origin) @ axes
        return (
            cam[..., [0, 2]]
            / np.maximum(cam[..., 1:2], 0.05)
            * (focal * size[0])
            * [1, -1]
            + size / 2
        )

    def evaluate(params, poses):
        screen = (pixels(poses[:, ids]) - xy[ids]) / scale[:, None]
        depth = (poses[:, 0] - origin) @ axes[:, 1]
        floor = poses[:, np.r_[A.FEET[0], A.FEET[1]], 2]
        base_floor = min(0, base[np.r_[A.FEET[0], A.FEET[1]], 2].min())
        residuals = [
            screen.reshape(len(params), -1),
            params * reg,
            ((depth - prior_depth) * 2)[:, None],
            np.minimum(floor - base_floor, 0) * 32,
        ]
        for start, end, samples, sigma in centerlines:
            # A point inside the visible shaft has no known fraction along the
            # bone. Compare it to the closest point on the projected segment.
            endpoints = pixels(poses[:, [start, end]])
            error = centerline_offsets(endpoints[:, 0], endpoints[:, 1], samples)
            residuals.append(error.reshape(len(params), -1) / sigma)
        for joints, point, outward, sigma in toes:
            residuals.append(toe_outline_offset(pixels(poses[:, joints]), point, outward) / sigma)
        torso = torso_alignment(poses)
        # Angular displacement has a soft cost near neutral and increases toward
        # inversion. Local coordinates leave spinning and dipping unconstrained.
        deviation = 1 - np.sum(torso * neutral_torso, axis=-1)
        residuals.append(deviation * torso_precision)
        if previous_torso is not None:
            relative_turn = (torso - previous_torso) * torso_precision[:, None]
            residuals.append(relative_turn.reshape(len(params), -1))
        if ears:
            # Read the tilt and apparent length of each visible ear-to-nose segment.
            # Their difference cancels a shared offset in the head's image position.
            face_pixels = pixels(poses[:, [A.NOSE, *ears]])
            error = face_pixels[:, :1] - face_pixels[:, 1:] - (xy[A.NOSE] - xy[ears])
            residuals.append((error / face_sigma[:, None]).reshape(len(params), -1))
        if ear_axis is not None:
            up = poses[:, 10] - poses[:, A.EARS].mean(axis=1)
            ear = poses[:, pinna]
            axis = pixels(ear + up) - pixels(ear)
            norm = np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-8)
            residuals.append((pinna_length * axis / norm - direction) / axis_sigma)
        if head_observed:
            head_points = pixels(poses[:, [9, 10]])
            error = head_points[:, 1] - head_points[:, 0] - head_vector
            residuals.append(error / head_uncertainty)
        if paired_shoulders:
            # Both collar landmarks may share an offset from the joint centres.
            # Their relative placement still distinguishes reversed shoulders.
            shoulders = pixels(poses[:, [11, 14]])
            error = shoulders[:, 0] - shoulders[:, 1] - observed_span
            length = np.linalg.norm(error, axis=1, keepdims=True)
            excess = np.maximum(0, length - span_uncertainty)
            residuals.append(error / np.maximum(length, 1e-8) * excess / visible_error)
        if facing is not None:
            # An annotated facing remains evidence after initialization. Measure
            # yaw in the stage plane so this term still allows a deep side dip.
            shoulders = poses[:, 11, :2] - poses[:, 14, :2]
            width = np.linalg.norm(shoulders, axis=1, keepdims=True)
            residuals.append((shoulders - width * left_axis) * angular_scale)
            hips = poses[:, 4, :2] - poses[:, 1, :2]
            # Allow hip and chest rotation to lead each other. Penalize a hip
            # solution that has crossed into the opposite heading hemisphere.
            residuals.append(np.minimum(hips @ left_axis, 0)[:, None] * angular_scale)
        if floor_contacts:
            residuals.append(poses[:, list(floor_contacts), 2] * 220)
        if observed_floor:
            clearance = poses[:, A.FLOOR_JOINTS, 2] - A.FLOOR_RADII[A.FLOOR_JOINTS]
            residuals.append(A.floor_penetration(clearance))
        elif floor_contacts:
            residuals.append(np.minimum(floor, 0) * 140)
        if seated_support:
            rim = body_surface.pelvic_base(poses)
            height = rim[..., 2]
            bottom = np.min(height, axis=1, keepdims=True)
            strength = 1. if seated_support["state"] == "contact" else .5
            residuals.append(bottom * (220 * strength))
            if seat_segment is not None:
                image_points = pixels(rim)
                fraction = np.clip((image_points - seat_start) @ seat_edge / seat_length_sq, 0., 1.)
                delta = (image_points - seat_start - fraction[..., None] * seat_edge) / contour_error
                # Multiple skin points can be equally low. Pick one consistent
                # with the part of the supporting edge visible in this view.
                energy = np.sum(delta**2, axis=-1) + ((height - bottom) * 220)**2
                weights = np.exp(-.5 * (energy - np.min(energy, axis=1, keepdims=True)))
                weights /= weights.sum(axis=1, keepdims=True)
                residuals.append(np.sum(weights[..., None] * delta, axis=1))
        for joint, radius, state, xy_surface, strength in floor_points:
            # The sole points already represent skin. At a knee or elbow the center
            # of the articulated joint lies a radius above the point touching the floor.
            surface = poses[:, joint] - [0., 0., radius]
            height = surface[:, 2:3]
            support_height = height * strength if state in ("contact", "inferred") else np.minimum(height, 0)
            residuals.append(support_height * 220)
            if xy_surface is not None:
                residuals.append((pixels(surface) - xy_surface) / contour_error)
        for ankle, foot, height in supporting_feet:
            # Contact with the underside of the shoe allows rolling on its edge,
            # but the upper cannot pass through the supporting floor.
            upper_clearance = sole_normal(poses, foot)[:, 2] * height
            residuals.append(np.minimum(0, upper_clearance)[:, None] * 220)
            residuals.append(np.minimum(0, poses[:, ankle, 2:3]) * 220)
        for joints, normals, offsets in masks:
            signed = pixels(poses[:, joints]) @ normals.T - offsets
            residuals.append(np.minimum(signed, 0).reshape(len(params), -1))
        for joint, target, *uncertainty in inferred_paths:
            sigma = uncertainty[0] if uncertainty else 16
            residuals.append((pixels(poses[:, joint]) - target) / sigma)
        for joints, edge, normal, radius in segments:
            shaft = poses[:, joints]
            depths = np.maximum((shaft - origin) @ axes[:, 1], .05)
            strip = partial_limb_residual(pixels(shaft), depths, edge, normal, radius * focal * size[0])
            residuals.append(strip.reshape(len(params), -1) / contour_error)
        # Each kneecap faces roughly in the direction of the pelvis. The
        # component perpendicular to the hip-to-ankle axis distinguishes
        # a bent knee from the mirror solution behind the dancer.
        pelvis_forward = poses[:, A.PELVIS] - poses[:, 0]
        pelvis_forward /= np.maximum(np.linalg.norm(pelvis_forward, axis=1, keepdims=True), 1e-8)
        for hip, knee, ankle in ((1, 2, 3), (4, 5, 6)):
            residuals.append(reversed_knee(poses[:, hip], poses[:, knee], poses[:, ankle],
                                          pelvis_forward)[:, None])
        for ankle, foot, foot_length, planted in ankle_frames:
            shin = poses[:, ankle-1] - poses[:, ankle]
            excess = shin_sole_excess(shin, sole_normal(poses, foot), foot_length, planted)
            residuals.append(excess[:, None])
        for triangle, area, uncertainty in sole_triangles:
            uv = pixels(poses[:, triangle])
            predicted = np.linalg.det(uv[:, 1:] - uv[:, :1])
            residuals.append(((predicted-area)/uncertainty)[:, None])
        # A root or head turned sideways in depth can place the same visible
        # screen landmarks on top of one another. Preserve the observed body
        # orientation, while allowing moderate tilt and head turns.
        if shoulder_slope is not None:
            # The contour of the collar provides a shoulder-line estimate even
            # if the other arm is behind the partner. Use the observed interval,
            # allowing either sign when the source is inconclusive.
            shoulder_line = poses[:, 11] - poses[:, 14]
            height_sine = shoulder_line[:, 2] / np.linalg.norm(shoulder_line, axis=1)
            lo, hi = np.sin(np.deg2rad(shoulder_slope))
            outside = height_sine - np.clip(height_sine, lo, hi)
            residuals.append((outside * 35)[:, None])
        residuals.append(skull_support(poses)[:, None] * 80)
        # A free rotation about the skull centre can fit a profile while
        # attaching the neck to the temple. Keep its underside near the
        # neck, with joint-scale tolerance for independent pitch and roll.
        residuals.append(skull_base_offset(poses) / A.JOINT_RADIUS)
        residuals.append(params[:, 3:6] * 5)
        residuals.append(params[:, 42:45] * 4)
        residuals.append(params[:, 45:48] * 4)
        residuals.append(params[:, 48:51] * 4)
        neck_axis = poses[:, 9] - poses[:, 8]
        chest_axis = poses[:, 8] - poses[:, A.WAIST]
        neck_axis /= np.maximum(np.linalg.norm(neck_axis, axis=1, keepdims=True), 1e-8)
        chest_axis /= np.maximum(np.linalg.norm(chest_axis, axis=1, keepdims=True), 1e-8)
        residuals.append((neck_axis - chest_axis) * 12)
        if previous is not None:
            travel = (poses[:, 0] - previous[0]) @ axes[:, 1]
            residuals.append((travel * 24)[:, None])
            # Visible landmarks stay governed by this page. Hidden ones inherit
            # a soft preference for their preceding body-relative orientation.
            relative = poses - poses[:, :1] - (previous - previous[:1])
            weight = np.where(statuses == 0, 11.0, 3.0)
            residuals.append((relative * weight[:, None]).reshape(len(params), -1))
            for _, _, end, surface in CHAINS:
                surface_ids = list(surface)
                change = (poses[:, surface_ids] - poses[:, end, None]) - (
                    previous[surface_ids] - previous[end]
                )
                distal_weight = np.where(statuses[surface_ids] == 1, 5.0, 18.0)
                residuals.append((change * distal_weight[:, None]).reshape(len(params), -1))
        if torso_upright:
            residuals.append(upright_torso_excess(poses) * 110)
        return np.concatenate(residuals, axis=1)

    return evaluate, pixels


def minimize(evaluate, num):
    step = 0.00005
    diff = np.eye(num) * step

    def jac(p):
        r = evaluate(np.vstack([p, p + diff]))
        return ((r[1:] - r[:1]) / step).T

    solution = least_squares(
        lambda p: evaluate(p[None])[0], np.zeros(num), jac=jac, max_nfev=90
    )
    return solution.x


@lru_cache(maxsize=3)
def surface_weights(region):
    shell = body_surface.WEIGHTS.reshape(-1, body_surface.SIDES, len(A.NAMES))
    if region == "back":
        rings = range(1, 4)
        sides = range(6, 12)
    elif region == "nape":
        rings = range(4, 6)
        sides = range(6, 12)
    elif region in ("left-flank", "right-flank"):
        rings = range(1, 3)
        sides = range(-2, 2) if region == "left-flank" else range(4, 8)
    elif region in ("left-shoulder", "right-shoulder"):
        rings = range(3, 5)
        sides = range(-2, 2) if region == "left-shoulder" else range(4, 8)
    else:
        raise ValueError(f"알 수 없는 접촉 부위 {region}")
    # Evaluate points inside each patch as well as along its physical edges.
    u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9))
    u, v = u.ravel()[:, None], v.ravel()[:, None]
    points = []
    for r in rings:
        for side in sides:
            a, b = side % body_surface.SIDES, (side + 1) % body_surface.SIDES
            lower = (1 - u) * shell[r, a] + u * shell[r, b]
            upper = (1 - u) * shell[r + 1, a] + u * shell[r + 1, b]
            points.append(lower * (1 - v) + upper * v)
    return np.concatenate(points)


def contact_site(pose, region, pixel, axes, origin, focal, size):
    """A weighted anatomical point that follows the partner throughout the fit."""
    weights = surface_weights(region)
    points = weights @ pose
    camera = (points - origin) @ axes
    screen = camera[:, [0, 2]] / camera[:, 1:2] * (focal * size[0]) * [1, -1] + size / 2
    return weights[np.argmin(np.linalg.norm(screen - pixel, axis=1))]


def nearest_contact_patch(pose, point, regions):
    """Return a point on the permitted anatomical patches in the body's coordinates."""
    if not regions:
        raise ValueError("손을 받치는 몸의 부위가 필요합니다.")
    candidates = np.concatenate([surface_weights(region) for region in regions])
    return candidates[np.argmin(np.linalg.norm(candidates @ pose - point, axis=1))]


def torso_ray_hits(pose, pixels, axes, origin, focal, size, *, far_side=False):
    """Return each ray's face, perspective weights, and depth. Missed rays have infinite depth."""
    cam = (body_surface.vertices(pose) - origin) @ axes
    screen = cam[:, [0, 2]] / np.maximum(cam[:, 1:2], .05) * (focal * size[0]) * [1, -1] + size / 2
    ids = body_surface.TRIANGLES
    tri = screen[ids]
    edges = (tri[:, 1:] - tri[:, :1]).transpose(0, 2, 1)
    valid = (abs(np.linalg.det(edges)) > 1e-6) & (cam[ids, 1] > .05).all(axis=1)
    tri, ids, edges = tri[valid], ids[valid], edges[valid]
    if not len(ids):
        return (np.zeros((len(pixels), 3), int), np.zeros((len(pixels), 3)),
                np.full(len(pixels), np.inf))
    offsets = np.asarray(pixels, dtype=float).reshape(-1, 2)[:, None, :] - tri[None, :, 0]
    uv = np.einsum("fij,pfj->pfi", np.linalg.inv(edges), offsets)
    bary = np.concatenate((1 - uv.sum(axis=2, keepdims=True), uv), axis=2)
    inside = (bary >= -1e-7).all(axis=2)
    inverse_depth = bary / cam[ids, 1]
    total = inverse_depth.sum(axis=2)
    order = np.where(inside, total if far_side else -total, np.inf)
    selected = (np.arange(len(pixels)), order.argmin(axis=1))
    divisor = np.where(inside.any(axis=1), total[selected], 1.)
    depth = np.where(inside.any(axis=1), 1 / divisor, np.inf)
    return ids[selected[1]], inverse_depth[selected] / divisor[:, None], depth


def front_surface_at(pose, pixels, axes, origin, focal, size, *, far_side=False):
    """Intersect camera rays with the torso. Return body-attached weights."""
    faces, bary, depth = torso_ray_hits(pose, pixels, axes, origin, focal, size, far_side=far_side)
    return [w @ body_surface.WEIGHTS[face] if np.isfinite(z) else None
            for face, w, z in zip(faces, bary, depth)]


def nearest_torso_outline(pose, pixel, axes, origin, focal, size):
    """For a missed torso ray, find the closest projected edge and its inward direction."""
    cam = (body_surface.vertices(pose) - origin) @ axes
    screen = cam[:, [0, 2]] / cam[:, 1:2] * (focal * size[0]) * [1, -1] + size / 2
    ids = np.asarray([(a, b) for face in body_surface.FACES
                      for a, b in zip(face, face[1:] + face[:1])])
    ids = ids[(cam[ids, 1] > .05).all(axis=1)]
    if not len(ids):
        return None
    start, end = ids.T
    delta = screen[end] - screen[start]
    t = np.clip(np.sum((pixel - screen[start]) * delta, axis=1)
                / np.maximum(1e-9, np.sum(delta * delta, axis=1)), 0., 1.)
    gap = pixel - (screen[start] + t[:, None] * delta)
    i = np.argmin(np.linalg.norm(gap, axis=1))
    bary = np.asarray([1 - t[i], t[i]]) / cam[ids[i], 1]
    weights = (bary / bary.sum()) @ body_surface.WEIGHTS[ids[i]]
    return weights, gap[i] / max(1e-9, np.linalg.norm(gap[i]))


def palm_edge_weights(palm, pose, project, direction, view_axis):
    """Select the point on the palm outline nearest the observed contact offset."""
    face = next(face for face, joints in zip(A.PALM_FACES, A.PALMS) if joints[0] == palm)
    corners = np.asarray(face)
    weights = np.eye(3)
    t = np.linspace(0, 1, 31)[:, None, None]
    outline = (weights * (1 - t) + np.roll(weights, -1, axis=0) * t).reshape(-1, 3)
    target = project(pose[[palm]])[0] + direction
    candidates = outline @ pose[corners]
    distance = np.linalg.norm(project(candidates) - target, axis=1)
    # The original pixel cannot distinguish palm edges projecting at the same
    # position. Select the visible, camera-facing edge in that case.
    nearest = np.flatnonzero(distance <= distance.min() + 1e-6)
    best = nearest[np.argmin(candidates[nearest] @ view_axis)]
    return corners, outline[best]


def limb_surface_gap(point, start, end, radius):
    """Signed distance from the palm centre to a limb capsule, with its radial vector."""
    segment = end - start
    t = np.sum((point - start) * segment, axis=-1) / np.maximum(
        np.sum(segment * segment, axis=-1), 1e-12
    )
    offset = point - (start + np.clip(t, 0, 1)[..., None] * segment)
    return np.linalg.norm(offset, axis=-1) - radius, offset


def limb_ray_site(start, end, radius, ray, far_side):
    """Intersect a camera ray with a capsule in camera coordinates (forward is +y)."""
    segment = end - start
    length = np.linalg.norm(segment)
    hits = []

    def roots(direction, origin):
        a = direction @ direction
        b = direction @ origin
        disc = b * b - a * (origin @ origin - radius * radius)
        if a < 1e-12 or disc < 0:
            return ()
        half = np.sqrt(disc)
        return ((-b - half) / a, (-b + half) / a)

    if length < 1e-8:
        depths = [v for v in roots(ray, -start) if v > 0]
        if not depths:
            return None
        depth = (max if far_side else min)(depths)
        return 0., depth * ray[1] - start[1]

    unit = segment / length
    axial_rate = ray @ unit
    axial_start = start @ unit
    for depth in roots(ray - axial_rate * unit, axial_start * unit - start):
        t = (depth * axial_rate - axial_start) / length
        if 0 <= t <= 1 and depth > 0:
            hits.append((depth, t))
    for t, center in ((0, start), (1, end)):
        for depth in roots(ray, -center):
            beyond = (depth * ray - center) @ unit
            if depth > 0 and (beyond <= 0 if t == 0 else beyond >= 0):
                hits.append((depth, t))
    if not hits:
        return None
    depth, t = (max if far_side else min)(hits)
    return t, depth * ray[1] - (start + t * segment)[1]


def head_outline_excess(joint, head):
    """Protrusion beyond the rendered head outline, in metres at the head plane."""
    head_depth = np.maximum(head[..., 1], .05)
    ratio = head_depth / np.maximum(joint[..., 1], .05)
    offset = joint[..., [0, 2]] * ratio[..., None] - head[..., [0, 2]]
    return np.maximum(0, np.linalg.norm(offset, axis=-1) + A.JOINT_RADIUS * ratio - A.HEAD_RADIUS)


def limb_cover_excess(joints, start, end, radius):
    """Match the depth and the perspective outline of a limb that fully hides a marker."""
    def screen(points):
        return points[..., [0, 2]] / np.maximum(.05, points[..., 1:2])

    delta = screen(end) - screen(start)
    offset = screen(joints) - screen(start)
    length_sq = np.sum(delta * delta, axis=-1)
    t = np.clip(np.sum(offset * delta, axis=-1) / np.maximum(length_sq, 1e-12), 0, 1)
    # A segment viewed end-on hides the marker behind the farther endpoint as well.
    t = np.where(length_sq < 1e-12, end[..., 1] > start[..., 1], t)
    depth = 1 / ((1-t) / np.maximum(.05, start[..., 1]) + t / np.maximum(.05, end[..., 1]))
    distance = depth * np.linalg.norm(offset - t[..., None] * delta, axis=-1)
    marker = A.JOINT_RADIUS * depth / np.maximum(.05, joints[..., 1])
    outside = np.maximum(0, distance + marker - radius)
    back = depth + np.sqrt(np.maximum(0, radius**2 - distance**2))
    in_front = np.maximum(0, back + A.JOINT_RADIUS - joints[..., 1])
    return np.concatenate((outside, in_front), axis=-1)


def torso_outline_weights(pose, axes, origin):
    """Silhouette tangent planes use the fitted skin vertices as moving anchors."""
    cam = (body_surface.vertices(pose) - origin) @ axes
    if (cam[:, 1] <= .05).any():
        return None
    try:
        hull = ConvexHull(cam[:, [0, 2]] / cam[:, 1:2])
    except QhullError:
        return None
    return body_surface.WEIGHTS[hull.vertices]


def torso_outline_excess(joints, outline, radii):
    """Distance by which each hidden marker protrudes from the silhouette cone."""
    normals = np.cross(outline, np.roll(outline, -1, axis=1))
    normals /= np.maximum(1e-10, np.linalg.norm(normals, axis=-1, keepdims=True))
    center = outline.mean(axis=1, keepdims=True)
    inward = normals * np.sign(np.sum(normals * center, axis=-1, keepdims=True))
    distance = joints @ inward.transpose(0, 2, 1)
    return np.maximum(0, radii - distance.min(axis=-1))


def hidden_trunk_excess(pose, outline, origin, axes):
    """Largest exposed amount in each skin ring from the hips to the shoulders."""
    trunk = body_surface.vertices(pose)[:, :5 * body_surface.SIDES]
    camera = (trunk - origin) @ axes
    excess = torso_outline_excess(camera, outline, 0)
    return excess.reshape(len(pose), -1, body_surface.SIDES).max(axis=-1)


def fit_together(
    bases, objectives, links, actor_ids, observed, status, axes, origin, focal, size,
    visible_limbs=(), occlusions=None,
):
    hands, sites, heads, limbs, touches, overlaps = [], [], [], [], [], []
    flat_palms, inferred_sites = [], []
    inferred_hands = []
    missing_outlines = []
    torso_orders = []
    actor_indices = {actor: i for i, actor in enumerate(actor_ids)}
    for link in links:
        if "heads" in link:
            a, b = (actor_ids.index(actor) for actor in link["heads"])
            heads.append((a, b, np.asarray(link["xy"])))
        elif "torso_order" in link:
            front, rear = link["torso_order"]
            if front == rear or front not in actor_indices or rear not in actor_indices:
                raise ValueError("몸통 앞뒤 순서는 서로 다른 두 사람을 가리켜야 합니다.")
            a, b = actor_indices[front], actor_indices[rear]
            if a in bases and b in bases:
                torso_orders.append((a, b))
        elif "torso_overlap" in link:
            front, rear = (actor_ids.index(actor) for actor in link["torso_overlap"])
            pixels = link["xy"]
            far = front_surface_at(bases[front], pixels, axes, origin, focal, size, far_side=True)
            near = front_surface_at(bases[rear], pixels, axes, origin, focal, size)
            for pixel, w, v in zip(pixels, far, near):
                sites_on_ray = []
                for actor, site in ((front, w), (rear, v)):
                    if site is None:
                        match = nearest_torso_outline(bases[actor], pixel, axes, origin, focal, size)
                        if match is None:
                            break
                        site, normal = match
                        missing_outlines.append((actor, site, pixel, normal))
                    sites_on_ray.append(site)
                if len(sites_on_ray) == 2:
                    overlaps.append((front, sites_on_ray[0], rear, sites_on_ray[1]))
        elif "inferred_hands" in link:
            (a, j), (b, k) = [(actor_ids.index(who), palm) for who, palm in link["inferred_hands"]]
            if a == b or any(palm not in (A.PALMS[0][0], A.PALMS[1][0]) for palm in (j, k)):
                raise ValueError("서로 다른 두 사람의 손바닥을 연결해야 합니다.")
            reach = sum(np.linalg.norm(bases[actor][palm + 1] - bases[actor][palm])
                        for actor, palm in ((a, j), (b, k)))
            inferred_hands.append((a, j, b, k, reach))
        elif "hands" in link:
            pair = [(actor_ids.index(actor), j) for actor, j in link["hands"]]
            if len(pair) != 2 or pair[0][0] == pair[1][0] or any(j not in (A.PALMS[0][0], A.PALMS[1][0]) for a, j in pair):
                raise ValueError("서로 다른 두 사람의 손바닥을 연결해야 합니다.")
            if "touch_xy" in link:
                pixel = np.asarray(link["touch_xy"], dtype=float)
                if pixel.shape != (2,) or not np.isfinite(pixel).all():
                    raise ValueError("두 손이 맞닿은 원본 화면 위치가 필요합니다.")
                edges = []
                for a, j in pair:
                    # With overlapping hands the contact can be visible while
                    # either palm centre is hidden. Only the contact pixel is
                    # measured in that case. Project the candidate outline there.
                    center = observed[a, j] if status[a, j] else objectives[a][1](bases[a][[j]])[0]
                    direction = pixel - center
                    ids, weights = palm_edge_weights(j, bases[a], objectives[a][1], direction, axes[:, 1])
                    edges.append((a, ids, weights))
                touches.append((edges, pixel))
            else:
                if any(not status[a, j] for a, j in pair):
                    raise ValueError("잡은 두 손을 직접 판독해야 합니다.")
                hands.append(pair)
        elif "inferred_surface" in link:
            (actor, joint), (other, regions) = link["inferred_surface"]
            a, b = actor_ids.index(actor), actor_ids.index(other)
            if status[a, joint] or actor == other or joint not in (A.PALMS[0][0], A.PALMS[1][0]):
                raise ValueError("가려진 손과 이를 받치는 상대를 구분해야 합니다.")
            site = link.get("body_site")
            if site is None:
                # A free wrist in the starting rig cannot identify which part
                # of the garment was held. Wait for a visible contact endpoint.
                continue
            image_target = link.get("contact_pixel")
            if image_target is not None:
                pixel, sigma = image_target
                candidates = np.concatenate([surface_weights(region) for region in regions])
                world = candidates @ bases[b]
                screen = objectives[b][1](world)
                # Allow sliding on the observed patch. A surface whose current
                # projection misses the transported pixel gives weaker depth evidence.
                distance = np.linalg.norm(screen - pixel, axis=1)
                width = np.linalg.norm(A.REST[joint+1] - A.REST[joint+2])
                travel = np.linalg.norm(world - site @ bases[b], axis=1)
                index = np.argmin((distance / sigma)**2 + (travel / width)**2)
                site = candidates[index]
                confidence = sigma / np.hypot(sigma, distance[index])
                image_target = pixel, sigma, confidence
            inferred_sites.append((a, joint, b, site, image_target, link.get("site_confidence", 1.)))
        elif "limb_contact" in link:
            (actor, j), (other, first, last) = link["limb_contact"]
            a, b = actor_ids.index(actor), actor_ids.index(other)
            if status[a, j] != 1 or b not in bases or (first, last) not in A.LIMB_RADIUS:
                raise ValueError("손 위치와 접촉한 상대 팔다리 구간을 확인해야 합니다.")
            limbs.append((a, j, b, first, last))
        else:
            (actor, j), (other, region) = link["surface"]
            a, b = actor_ids.index(actor), actor_ids.index(other)
            if not status[a, j] or b not in bases:
                raise ValueError("접촉한 손과 상대 몸이 원본에 있어야 합니다.")
            w = contact_site(
                bases[b], region, observed[a, j], axes, origin, focal, size
            )
            sites.append((a, j, b, w))
            if link.get("flat_palm"):
                # The palm center alone leaves wrist roll unconstrained. Both
                # edges of a visibly flat palm lie against the garment.
                hand = next(ids for ids in A.PALMS if ids[0] == j)
                rays = objectives[a][1](bases[a][list(hand)])
                surface = front_surface_at(bases[b], rays, axes, origin, focal, size)
                flat_palms.extend((a, k, b, face) for k, face in zip(hand, surface)
                                  if face is not None)
    foreground = []
    for item in visible_limbs:
        actor, first, last = item["limb"]
        a = actor_ids.index(actor)
        mix = np.linspace(0.12, 0.88, 5)
        samples = (1 - mix[:, None]) * bases[a][first] + mix[:, None] * bases[a][last]
        pixels = objectives[a][1](samples)
        for other in item["bodies"]:
            b = actor_ids.index(other)
            weights = front_surface_at(bases[b], pixels, axes, origin, focal, size)
            for t, w in zip(mix, weights):
                if w is not None:
                    foreground.append((a, first, last, t, b, w))
    hidden_joints = []
    torso_covers = {}
    trunk_margins = {}
    covered_shafts = []
    limb_covers = []
    behind_heads = []
    for actor, regions in (occlusions or {}).items():
        a = actor_ids.index(int(actor))
        for region in regions:
            if "by_limb" in region or "by_head" in region:
                head = "by_head" in region
                if head:
                    owner, start, end = region["by_head"], 10, 10
                    radius = A.HEAD_RADIUS
                else:
                    owner, start, end = region["by_limb"]
                    radius = A.LIMB_RADIUS.get((start, end))
                b = actor_ids.index(owner)
                if b not in bases or radius is None:
                    raise ValueError("가린 인물과 신체 부위를 확인해야 합니다.")
                if not head and region.get("cover") == "limb":
                    limb_covers.append((a, region["joints"], b, start, end, radius))
                    continue
                cam = (bases[b][[start, end]] - origin) @ axes
                if head:
                    behind_heads.append((a, region["joints"], b))
                for j in region["joints"]:
                    ray = (bases[a][j] - origin) @ axes
                    ray /= max(np.linalg.norm(ray), 1e-9)
                    hit = limb_ray_site(*cam, radius, ray, head or a != b)
                    if head and hit is None:
                        # The source establishes that the joint is behind the
                        # head even when the current model misses its silhouette.
                        hit = (0., 0.)
                    if hit is not None:
                        t, offset = hit
                        w = np.zeros(len(A.NAMES))
                        w[start] += 1 - t
                        w[end] += t
                        hidden_joints.append((a, j, b, w, offset))
                continue
            if "by" not in region:
                continue
            b = actor_ids.index(region["by"])
            joints = region["joints"]
            pixels = objectives[a][1](bases[a][joints])
            cover = region.get("cover") == "torso"
            # A segment physically behind its own rib cage is beyond its far
            # skin. Placing it just past the near skin embeds it in the body.
            far_side = a != b or cover
            surface = front_surface_at(bases[b], pixels, axes, origin, focal, size, far_side=far_side)
            if cover:
                torso_covers.setdefault((a, b), set()).update(joints)
                if region.get("hidden_surface") == "trunk" and a != b:
                    margin = region.get("exposed_width_px", 0.)
                    if not np.isfinite(margin) or margin < 0:
                        raise ValueError("보이는 몸통 너비에는 0 이상의 화소 수가 필요합니다.")
                    trunk_margins[a, b] = margin
                if "hidden_limb" in region:
                    start, end = region["hidden_limb"]
                    radius = A.LIMB_RADIUS[start, end]
                    fractions = np.linspace(.12, .88, 5)
                    points = bases[a][start] + fractions[:, None] * (bases[a][end] - bases[a][start])
                    rays = objectives[a][1](points)
                    far = front_surface_at(bases[b], rays, axes, origin, focal, size, far_side=True)
                    for t, pixel, target in zip(fractions, rays, far):
                        if target is None:
                            site = nearest_torso_outline(bases[b], pixel, axes, origin, focal, size)
                            if site is None:
                                continue
                            target = site[0]
                        covered_shafts.append((a, start, end, t, radius, b, target))
            for joint, pixel, weights in zip(joints, pixels, surface):
                if weights is None and cover:
                    nearest = nearest_torso_outline(bases[b], pixel, axes, origin, focal, size)
                    if nearest is not None:
                        weights = nearest[0]
                if weights is not None:
                    hidden_joints.append((a, joint, b, weights, 0.0))
    covered_torsos = []
    for (a, b), joints in torso_covers.items():
        weights = torso_outline_weights(bases[b], axes, origin)
        if weights is not None:
            ids = sorted(joints)
            radii = np.array([A.HEAD_RADIUS if j == 10 else A.JOINT_RADIUS for j in ids])
            covered_torsos.append((a, ids, b, weights, radii))
    group = sorted(
        {a for pair in hands for a, j in pair}
        | {v for a, j, b, k, reach in inferred_hands for v in (a, b)}
        | {actor for front, w, rear, v in overlaps for actor in (front, rear)}
        | {actor for pair in torso_orders for actor in pair}
        | {actor for actor, site, pixel, normal in missing_outlines}
        | {a for edges, xy in touches for a, ids, weights in edges}
        | {v for a, b, xy in heads for v in (a, b)}
        | {v for a, j, b, w in sites for v in (a, b)}
        | {v for a, j, b, *_ in inferred_sites for v in (a, b)}
        | {v for a, ids, b, w, radii in covered_torsos for v in (a, b)}
        | {v for a, ids, b, start, end, radius in limb_covers for v in (a, b)}
        | {v for a, j, b, w, offset in hidden_joints for v in (a, b)}
        | {v for a, j, b, first, last in limbs for v in (a, b)}
        | {v for a, first, last, t, b, w in foreground for v in (a, b)}
    )
    if not group:
        return {}

    def evaluate(params):
        blocks = params.reshape(len(params), len(group), PARAMETERS)
        poses = {a: articulate(bases[a], blocks[:, k]) for k, a in enumerate(group)}
        residuals = [
            objectives[a][0](blocks[:, k], poses[a]) for k, a in enumerate(group)
        ]
        for (a, j), (b, k) in hands:
            gap = poses[a][:, j] - poses[b][:, k]
            residuals.append((gap @ axes[:, 1])[:, None] * 225)
            # Visible hands can have different palm centres in a closed grip.
            # A fingerless rig still needs them to lie within one palm's reach.
            residuals.append(np.maximum(0, np.linalg.norm(gap, axis=1) - .035)[:, None] * 240)
        for a, j, b, k, reach in inferred_hands:
            distance = np.linalg.norm(poses[a][:, j] - poses[b][:, k], axis=-1)
            residuals.append(np.maximum(0, distance - reach)[:, None] / (reach * .25))
        for actor, site, pixel, normal in missing_outlines:
            gap = (pixel - objectives[actor][1](site @ poses[actor])) @ normal
            residuals.append(np.maximum(0, gap)[:, None] / 15)
        for front, rear in torso_orders:
            residuals.append(torso_order_excess(poses[front], poses[rear], axes[:, 1]) * 240)
        for front, w, rear, v in overlaps:
            crossing = (w @ poses[front] - v @ poses[rear]) @ axes[:, 1]
            residuals.append((np.maximum(0, crossing) * 200)[:, None])
        for edges, xy in touches:
            (a, ids, w), (b, other, v) = edges
            first = w @ poses[a][:, ids]
            second = v @ poses[b][:, other]
            residuals.append((first - second) * 215)
            residuals.append((objectives[a][1]((first + second) / 2) - xy) / 7)
        for a, b, xy in heads:
            h1, h2 = poses[a][:, 10], poses[b][:, 10]
            gap = np.linalg.norm(h1 - h2, axis=1) - 2 * A.HEAD_RADIUS
            residuals.append(gap[:, None] * 260)
            residuals.append((objectives[a][1]((h1 + h2) / 2) - xy) / 6)
        for a, j, b, w, offset in hidden_joints:
            in_front = (w @ poses[b] - poses[a][:, j]) @ axes[:, 1]
            residuals.append((np.maximum(0, in_front + offset + A.JOINT_RADIUS) * 180)[:, None])
        for a, start, end, t, radius, b, target in covered_shafts:
            point = (1 - t) * poses[a][:, start] + t * poses[a][:, end]
            protrusion = (target @ poses[b] - point) @ axes[:, 1] + radius
            residuals.append((np.maximum(0, protrusion) * 180)[:, None])
        for a, ids, b, weights, radii in covered_torsos:
            joints = (poses[a][:, ids] - origin) @ axes
            outline = (weights @ poses[b] - origin) @ axes
            residuals.append(torso_outline_excess(joints, outline, radii) * 180)
            if (a, b) in trunk_margins:
                # The source hides the whole trunk, from hip to shoulder. A
                # centre joint can be covered while an entire flank sticks out.
                excess = hidden_trunk_excess(poses[a], outline, origin, axes)
                depth = (poses[a][:, 0] - origin) @ axes[:, 1]
                allowance = trunk_margins[a, b] * depth / (focal * size[0])
                residuals.append(np.maximum(0., excess - allowance[:, None]) * 180)
        for a, joints, b in behind_heads:
            hidden_camera = (poses[a][:, joints] - origin) @ axes
            head_camera = (poses[b][:, 10:11] - origin) @ axes
            residuals.append(head_outline_excess(hidden_camera, head_camera) * 200)
        for a, joints, b, start, end, radius in limb_covers:
            hidden = (poses[a][:, joints] - origin) @ axes
            limb = (poses[b][:, [start, end]] - origin) @ axes
            residuals.append(limb_cover_excess(hidden, limb[:, :1], limb[:, 1:], radius) * 180)
        for a, j, b, w in sites:
            # Palm and recipient move in the same solve, on all three axes.
            # The anatomical contact target moves when its torso turns or tilts.
            residuals.append((poses[a][:, j] - w @ poses[b]) * 170)
        for a, j, b, w, image_target, strength in inferred_sites:
            # The hand may slide within its own width while its palm is hidden.
            # Its support is attached to the moving partner, not to the camera.
            gap = poses[a][:, j] - w @ poses[b]
            radius = np.linalg.norm(A.REST[j + 1] - A.REST[j + 2]) / 2
            distance = np.linalg.norm(gap, axis=1, keepdims=True)
            excess = gap * np.maximum(0, 1 - radius / np.maximum(distance, 1e-9))
            if image_target is None:
                residuals.append(excess * (150 * strength))
            else:
                pixel, sigma, confidence = image_target
                residuals.append((objectives[a][1](poses[a][:, j])-pixel) / sigma)
                residuals.append((excess @ axes[:, 1])[:, None] * (150 * confidence))
        for a, j, b, w in flat_palms:
            clearance = (w @ poses[b] - poses[a][:, j]) @ axes[:, 1]
            residuals.append(((clearance - 0.5 * A.JOINT_RADIUS) * 200)[:, None])
        for a, j, b, first, last in limbs:
            gap, radial = limb_surface_gap(
                poses[a][:, j], poses[b][:, first], poses[b][:, last],
                A.LIMB_RADIUS[first, last],
            )
            residuals.append((gap * 170)[:, None])
            residuals.append((np.maximum(0, radial @ axes[:, 1]) * 170)[:, None])
        for a, first, last, t, b, w in foreground:
            limb = (1 - t) * poses[a][:, first] + t * poses[a][:, last]
            behind = (limb - w @ poses[b]) @ axes[:, 1]
            residuals.append(np.maximum(0, behind + 0.018)[:, None] * 180)
        return np.concatenate(residuals, axis=1)

    solution = minimize(evaluate, PARAMETERS * len(group)).reshape(
        len(group), PARAMETERS
    )
    return {
        a: articulate(bases[a], solution[k : k + 1])[0] for k, a in enumerate(group)
    }


def build(baseline, observations, output, previous=None, video=None):
    notes = json.loads(Path(observations).read_text())
    frames = np.array([row["frame"] for row in notes["pages"]], dtype=int)
    if len(frames) == 0 or np.any(np.diff(frames) != 1):
        raise ValueError("원본 프레임 번호가 연속된 판독 구간만 내보낼 수 있습니다.")
    with np.load(baseline) as inp:
        size = inp["size"]
        if not np.array_equal(size, notes["size"]):
            raise ValueError("판독한 원본의 해상도가 다릅니다.")
        full_span = inp["span"]
        all_xyz = inp["xyz"]
        actors = sorted({int(a) for row in notes["pages"] for a in row["actors"]})
        shot_starts = np.asarray(notes.get("cuts", inp["cuts"]), dtype=int)
        metadata = {
            k: inp[k][frames] for k in ("camera_origin", "camera_axes", "focal")
        }
        metadata.update(
            fps=inp["fps"], size=size, actor_names=inp["actor_names"][actors]
        )
        templates = {}
        new_templates = {}
        room_observed = any("stationary_room" in row for row in notes["pages"])
        for a in actors:
            rest = body_template(all_xyz[full_span[:, a] >= 0, a])
            rest = size_collar(rest, notes["pages"], a, all_xyz[frames, a], metadata)
            new_templates[a] = rest
            templates[a] = rest if room_observed else size_torso_from_support(rest, notes["pages"], a, metadata)
    last_pose = {}
    preceding_stage = None
    carried_camera = None
    carried_shift = np.zeros(2)
    preceding_body = {}
    camera_keys = ("camera_axes", "camera_origin", "focal")
    reference_frames = {row["room_tracks"]["reference_frame"] for row in notes["pages"]
                        if "room_tracks" in row}
    room_references = {}
    if previous is not None:
        with np.load(previous) as prior:
            if (int(prior["source_frame"][-1]) + 1 != frames[0]
                    or str(prior["source"]) != notes["source"]
                    or not np.array_equal(prior["size"], size)):
                raise ValueError("같은 영상에서 바로 앞 장까지 만든 자세 파일이 필요합니다.")
            if "stage_rotation" in prior:
                preceding_stage = prior["stage_rotation"][-1], prior["stage_offset"][-1]
            if "fixed_stage" in prior and prior["fixed_stage"][-1]:
                carried_camera = {k: prior[k][-1] for k in ("camera_axes", "camera_origin", "focal")}
            for ref in reference_frames:
                index = int(ref - prior["source_frame"][0])
                if 0 <= index < len(prior["source_frame"]) and prior["source_frame"][index] == ref:
                    room_references[ref] = tuple(prior[k][index] for k in camera_keys)
            if "stage_xy_shift" in prior:
                carried_shift = prior["stage_xy_shift"][-1]
            if notes["pages"][0].get("continuous_action"):
                start = max(int(prior["cuts"][-1]), len(prior["source_frame"]) - 4)
                recent, states = prior["xyz"][start:], prior["status"][-1]
                preceding_body = {actor: (recent[:, k], states[k])
                                  for k, actor in enumerate(prior["actor_ids"])}
            for k, actor in enumerate(prior["actor_ids"]):
                if actor not in actors:
                    continue
                if "rest_templates" in prior:
                    templates[actor] = prior["rest_templates"][k]
                    new_templates.pop(actor, None)
                if prior["span"][-1, k] >= 0:
                    last_pose[actor] = prior["xyz"][-1, k]
    baseline_axes = metadata["camera_axes"]
    baseline_origin = metadata["camera_origin"]
    baseline_focal = metadata["focal"].copy()
    rotation, offset = stage_basis(notes["pages"], frames, shot_starts, metadata, templates,
                                   video, preceding_stage)
    metadata["stage_rotation"], metadata["stage_offset"] = rotation, offset
    metadata["camera_axes"] = rotation @ baseline_axes
    metadata["camera_origin"] = (rotation @ baseline_origin[:, :, None])[:, :, 0]
    metadata["camera_origin"][:, 2] -= offset
    shifts = np.zeros((len(frames), 2))
    if frames[0] not in shot_starts:
        shifts[np.cumsum(np.isin(frames, shot_starts)) == 0] = carried_shift
    metadata["stage_xy_shift"] = shifts
    metadata["camera_origin"][:, :2] += shifts
    metadata["fixed_stage"] = stage_camera.fixed_cameras(
        metadata, baseline_axes, frames, shot_starts, notes["pages"], templates,
        carried_camera, support_observations,
    )
    fixed = metadata["fixed_stage"]
    calibration_frames = [i for i in np.flatnonzero(fixed) if "room_tracks" not in notes["pages"][i]]
    if new_templates and calibration_frames:
        pages = [notes["pages"][i] for i in calibration_frames]
        calibrated = {k: metadata[k][calibration_frames] for k in ("focal", "camera_axes", "camera_origin")}
        calibrated["size"] = size
        for actor, rest in new_templates.items():
            templates[actor] = size_torso_from_support(rest, pages, actor, calibrated)
    for actor in new_templates:
        templates[actor] = balance_trunk_and_legs(templates[actor], notes["pages"], actor)
    rotation[fixed] = metadata["camera_axes"][fixed] @ baseline_axes[fixed].transpose(0, 2, 1)
    displacement = metadata["camera_origin"][fixed] - (rotation[fixed] @ baseline_origin[fixed, :, None])[:, :, 0]
    shifts[fixed], offset[fixed] = displacement[:, :2], -displacement[:, 2]
    shape = (len(frames), len(actors), len(A.NAMES))
    xyz = np.full((*shape, 3), np.nan, np.float32)
    observed = np.full((*shape, 2), np.nan, np.float32)
    status = np.zeros(shape, np.uint8)
    before = np.full((*shape, 2), np.nan, np.float32)
    projected = before.copy()
    span = np.full(shape[:2], -1, np.int32)
    paths = occluded_paths(notes["pages"], set(shot_starts))
    for i, row in enumerate(notes["pages"]):
        f = frames[i]
        bases = {}
        objectives = {}
        continuous = row.get("continuous_action", False)
        if continuous:
            if f not in shot_starts:
                raise ValueError("촬영 전환이 있는 장에서만 앞 무대 위치를 연결할 수 있습니다.")
            history = preceding_body
            if i:
                earlier_cuts = np.flatnonzero(np.isin(frames[:i], shot_starts))
                begin = max(i-4, int(earlier_cuts[-1]) if len(earlier_cuts) else 0)
                history = {who: (xyz[begin:i, a], status[i-1, a]) for a, who in enumerate(actors)}
            start_origin = metadata["camera_origin"][i].copy()
            turn, new_origin = stage_camera.camera_at_cut(
                history, row, metadata["camera_axes"][i], start_origin, metadata["focal"][i], size,
            )
            ends = np.flatnonzero(np.isin(frames[i+1:], shot_starts))
            sl = slice(i, i+1+int(ends[0]) if len(ends) else len(frames))
            metadata["camera_origin"][sl] = (metadata["camera_origin"][sl]-start_origin) @ turn.T + new_origin
            metadata["camera_axes"][sl] = turn @ metadata["camera_axes"][sl]
            rotation[sl] = turn @ rotation[sl]
            delta = metadata["camera_origin"][sl] - (rotation[sl] @ baseline_origin[sl, :, None])[:, :, 0]
            shifts[sl], offset[sl] = delta[:, :2], -delta[:, 2]
        tracks = row.get("room_tracks")
        if tracks is not None:
            ref = tracks["reference_frame"]
            if ref >= f or ref not in room_references or np.any((shot_starts > ref) & (shot_starts <= f)):
                raise ValueError("같은 촬영 구간 안에서 먼저 확인한 배경 기준 장이 필요합니다.")
            camera = stage_camera.room_track_camera(tracks, room_references[ref], size)
            for key, value in zip(camera_keys, camera):
                metadata[key][i] = value
            rotation[i] = camera[0] @ baseline_axes[i].T
            delta = camera[1] - rotation[i] @ baseline_origin[i]
            shifts[i], offset[i] = delta[:2], -delta[2]
            # Only a stationary room calibration can be carried forward without new marks.
            metadata["fixed_stage"][i] = False
        if f in reference_frames:
            room_references[f] = tuple(metadata[key][i].copy() for key in camera_keys)
        observed_camera = metadata["fixed_stage"][i] or tracks is not None
        for a, actor in enumerate(actors):
            if str(actor) not in row["actors"]:
                continue
            for j, (x, y, s) in row["actors"][str(actor)].items():
                observed[i, a, int(j)] = [x, y]
                status[i, a, int(j)] = {"visible": 1, "contour": 2}[s]
            base = all_xyz[f, actor]
            if np.isfinite(base).all():
                camera = (base - baseline_origin[i]) @ baseline_axes[i]
                before[i, a] = (
                    camera[:, [0, 2]]
                    / camera[:, 1:2]
                    * (baseline_focal[i] * size[0])
                    * [1, -1]
                    + size / 2
                )
            if not np.isfinite(base).all():
                candidates = np.flatnonzero(
                    (full_span[:, actor] >= 0)
                    & np.isfinite(all_xyz[:, actor]).all((1, 2))
                )
                if not len(candidates):
                    raise ValueError(f"인물 {actor}의 뼈 길이 기준이 없습니다.")
                base = all_xyz[candidates[np.argmin(abs(candidates - f))], actor]
            base = base @ rotation[i].T
            base[:, 2] -= offset[i]
            base[:, :2] += shifts[i]
            prev = None
            if f not in shot_starts or continuous:
                if not i:
                    prev = last_pose.get(actor)
                elif span[i - 1, a] >= 0:
                    prev = xyz[i - 1, a]
            face = row.get("facing", {}).get(str(actor))
            if observed_camera:
                camera = tuple(metadata[k][i] for k in ("camera_axes", "camera_origin", "focal"))
                root = stage_camera.observed_root(
                    row["actors"][str(actor)], row.get("floor_contacts", {}).get(str(actor), []),
                    camera, size, prev, templates[actor], base[0],
                )
                base = base + (root - base[0])
            if face is not None:
                head_face = row.get("head_facing", {}).get(str(actor))
                base = initial_pose(
                    templates[actor],
                    base,
                    metadata["camera_axes"][i],
                    face,
                    prev,
                    head_face,
                )
            elif prev is not None:
                # The automatic rig can have different proportions. On a continuous
                # shot the last fitted skeleton keeps its lengths when facing is hidden.
                base = prev + (base[0] - prev[0]) if observed_camera else prev.copy()
            base = base.astype(float)
            axes, origin, focal = (
                metadata[k][i] for k in ("camera_axes", "camera_origin", "focal")
            )
            slope = row.get("shoulder_slope", {}).get(str(actor))
            base = orient_digitized_soles(base, observed[i, a], status[i, a], axes, origin, focal, size)
            floor_contacts = row.get("floor_contacts", {}).get(str(actor), [])
            occlusions = row.get("occlusions", {}).get(str(actor), [])
            objective, pixels = pose_objective(
                base,
                axes,
                origin,
                focal,
                size,
                observed[i, a],
                status[i, a],
                prev,
                slope,
                floor_contacts,
                occlusions,
                paths[i].get(str(actor), []),
                face,
                row.get("landmark_bounds", {}).get(str(actor), []),
                row.get("floor_surfaces", {}).get(str(actor), []),
                row.get("limb_contours", {}).get(str(actor), []),
                row.get("limb_centerlines", {}).get(str(actor), []),
                row.get("ear_axis", {}).get(str(actor)),
                stage_camera.observed_floor(row),
                row.get("seated_support", {}).get(str(actor)),
                row.get("toe_outlines", {}).get(str(actor), []),
                row.get("torso_upright", {}).get(str(actor), False),
            )
            initial = minimize(
                lambda params: objective(params, articulate(base, params)), PARAMETERS
            )
            pose = articulate(base, initial[None])[0]
            span[i, a] = actor
            xyz[i, a], projected[i, a] = pose, pixels(pose)
            bases[a] = pose
            objectives[a] = pose_objective(
                pose,
                axes,
                origin,
                focal,
                size,
                observed[i, a],
                status[i, a],
                prev,
                slope,
                floor_contacts,
                occlusions,
                paths[i].get(str(actor), []),
                face,
                row.get("landmark_bounds", {}).get(str(actor), []),
                row.get("floor_surfaces", {}).get(str(actor), []),
                row.get("limb_contours", {}).get(str(actor), []),
                row.get("limb_centerlines", {}).get(str(actor), []),
                row.get("ear_axis", {}).get(str(actor)),
                stage_camera.observed_floor(row),
                row.get("seated_support", {}).get(str(actor)),
                row.get("toe_outlines", {}).get(str(actor), []),
                row.get("torso_upright", {}).get(str(actor), False),
            )
        links = row.get("links", [])
        visible_limbs = row.get("visible_limbs", [])
        if links or visible_limbs or row.get("occlusions"):
            fitted = fit_together(
                bases,
                objectives,
                links,
                actors,
                observed[i],
                status[i],
                axes,
                origin,
                focal,
                size,
                visible_limbs,
                row.get("occlusions"),
            )
            for a, pose in fitted.items():
                xyz[i, a], projected[i, a] = pose, objectives[a][1](pose)
    np.savez_compressed(
        output,
        **metadata,
        xyz=xyz,
        span=span,
        focus=span >= 0,
        cuts=np.unique(np.r_[0, shot_starts[(shot_starts >= frames[0]) & (shot_starts <= frames[-1])] - frames[0]]),
        source_frame=frames,
        actor_ids=actors,
        rest_templates=np.stack([templates[a] for a in actors]),
        observed_px=observed,
        status=status,
        baseline_px=before,
        projected_px=projected,
        source=notes["source"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("observations", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--previous", type=Path, help="같은 영상의 바로 앞 판독 구간")
    cli.add_argument("--video", type=Path, help="무대 수직선을 확인할 전편 원본")
    args = cli.parse_args()
    build(args.baseline, args.observations, args.output, args.previous, args.video)
