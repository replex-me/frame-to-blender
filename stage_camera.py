"""Recover a fixed camera's floor horizon from observed orthogonal room edges."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import anatomy


def observed_floor(row):
    """A support observation puts every performer in the same floor half-space."""
    return any(any(row.get(key, {}).values())
               for key in ("floor_contacts", "floor_surfaces", "seated_support"))


def room_track_camera(observation, reference, size):
    """Recover pan, tilt, roll and optical zoom from matched stationary scene features."""
    ax, origin, focal = reference
    size = np.asarray(size, dtype=float)
    source = np.asarray(observation["reference_xy"], dtype=float)
    target = np.asarray(observation["xy"], dtype=float)
    if (source.ndim != 2 or source.shape[1] != 2 or source.shape != target.shape
            or len(source) < 4 or not np.isfinite([source, target]).all()
            or np.linalg.matrix_rank(source - source.mean(axis=0)) < 2):
        raise ValueError("두 화면에 걸쳐 식별한 무대의 고정점이 필요합니다.")
    uv = (source - size/2) / (size[0] * focal)
    rays = np.column_stack([uv[:, 0], np.ones(len(uv)), -uv[:, 1]])

    def residual(params):
        turned = Rotation.from_rotvec(params[:3]).apply(rays)
        plane = turned[:, [0, 2]] / np.maximum(turned[:, 1:2], 1e-8)
        return (plane * [1, -1] * size[0] * focal * np.exp(params[3]) + size/2 - target).ravel()

    fit = least_squares(residual, np.zeros(4), loss="soft_l1")
    if not fit.success or np.linalg.matrix_rank(fit.jac) < 4:
        raise ValueError("무대 고정점에서 카메라 회전과 확대를 구분할 수 없습니다.")
    return ax @ Rotation.from_rotvec(fit.x[:3]).as_matrix().T, origin, focal * np.exp(fit.x[3])


def room_calibration(observation):
    """Fit a division lens and three perpendicular vanishing directions to polylines."""
    size = np.asarray(observation["size"], dtype=float)
    if size.shape != (2,) or not np.isfinite(size).all() or size.min() <= 0:
        raise ValueError("방 모서리를 판독한 화면 크기가 필요합니다.")
    width = size[0]
    groups = []
    for index, name in enumerate(("across", "depth", "up")):
        points = [np.asarray(line, float) for line in observation[name]]
        if len(points) < 2 or any(
            p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all()
            for p in points
        ):
            raise ValueError("수직과 바닥의 두 방향마다 서로 다른 직선이 필요합니다.")
        groups.extend((index, (p - size/2) / width) for p in points)

    def residual(params):
        rot = Rotation.from_rotvec(params[:3]).as_matrix()
        focal = np.exp(params[3])
        errors = []
        for direction, samples in groups:
            radius2 = np.sum(samples**2, axis=1, keepdims=True)
            xy = samples / (1 + params[4] * radius2)
            rays = np.column_stack((xy[:, 0], np.full(len(xy), focal), -xy[:, 1]))
            normal = np.cross(rot[:, direction], rays.mean(axis=0))
            normal /= max(np.linalg.norm(normal), 1e-12)
            errors.extend(width * (rays @ normal))
        return errors

    # Beyond either limit the division mapping has a pole or turns back inside the image.
    radius2 = np.sum((size/(2*width))**2)
    limit = np.nextafter(1/radius2, 0.)
    fit = least_squares(residual, [0, 0, 0, 0, 0], loss="soft_l1",
                        bounds=([-np.inf]*4+[-limit], [np.inf]*4+[limit]))
    if not fit.success or np.linalg.matrix_rank(fit.jac) < len(fit.x):
        raise ValueError("관측한 모서리로 카메라 방향과 초점거리를 구분할 수 없습니다.")
    up = Rotation.from_rotvec(fit.x[:3]).as_matrix()[:, 2]
    if up[2] < 0:
        up = -up
    return np.exp(fit.x[3]), up, fit.x[4]


def height_from_supported_shins(pages, templates, focal, up, size):
    """Bound camera height with a planted ankle ray and the length of its shin."""
    leg_heights = []
    for actor, rest in templates.items():
        for knee, ankle, shoe in zip((5, 2), (6, 3), anatomy.FEET):
            bounds = []
            length = np.linalg.norm(rest[knee] - rest[ankle])
            for row in pages:
                who = str(actor)
                marks = row["actors"].get(who, {})
                contacts = set(row.get("floor_contacts", {}).get(who, ()))
                contacts.difference_update(row.get("inferred_floor_contacts", {}).get(who, ()))
                sole = [j for j in shoe if j in contacts and str(j) in marks]
                if not sole or str(ankle) not in marks or str(knee) not in marks:
                    continue
                points = np.array([marks[str(j)][:2] for j in (ankle, knee)])
                uv = (points - size / 2) / (focal * size[0])
                rays = np.column_stack((uv[:, 0], np.ones(2), -uv[:, 1]))
                rays /= np.linalg.norm(rays, axis=1, keepdims=True)
                sine = np.linalg.norm(np.cross(*rays))
                down = -rays[0] @ up
                if sine > 1e-6 and down > 0:
                    ankle_height = rest[ankle, 2] - np.median(rest[sole, 2])
                    bounds.append(ankle_height + length * down / sine)
            if len(bounds) >= 3:
                # A foreshortened shin leaves a loose upper bound. A lower
                # quartile limits its influence without selecting one extreme pixel.
                leg_heights.append(np.percentile(bounds, 25))
    return np.median(leg_heights) if leg_heights else None


def fixed_cameras(metadata, raw_axes, frames, cuts, pages, templates, carried, support):
    """The camera stays fixed only where the original confirmed a stationary shot."""
    fixed = np.zeros(len(frames), bool)
    calibrated = [i for i, row in enumerate(pages) if "stationary_room" in row]
    bounds = np.unique(np.r_[0, np.flatnonzero(np.isin(frames[1:], cuts)) + 1,
                             np.asarray(calibrated, dtype=int), len(frames)])
    for lo, hi in zip(bounds, bounds[1:]):
        sl = slice(lo, hi)
        obs = pages[lo].get("stationary_room")
        if obs is None:
            if lo or frames[lo] in cuts or carried is None:
                continue
            camera = carried
        else:
            focal, up, _ = room_calibration(obs)
            raw = raw_axes[lo]
            rotate = Rotation.align_vectors([[0., 0., 1.]], [raw @ up])[0].as_matrix()
            axes = rotate @ raw
            local = dict(size=metadata["size"], focal=np.full(hi-lo, focal))
            heights = []
            for actor, rest in templates.items():
                length = np.linalg.norm(rest[9] - rest[0])
                for _, foot, torso in support(pages[sl], actor, local):
                    if torso[2] > 0 and up @ foot < 0:
                        heights.append(-(up @ foot)*length / np.linalg.norm(torso))
            height = height_from_supported_shins(pages[sl], templates, focal, up, metadata["size"])
            if height is None:
                if not heights:
                    raise ValueError("무대 높이를 구할 디딘 다리 또는 몸통과 구두 관측이 필요합니다.")
                height = np.median(heights)
            origin = metadata["camera_origin"][lo].copy()
            origin[2] = height
            camera = {"camera_axes": axes, "camera_origin": origin, "focal": focal}
        for key, value in camera.items():
            metadata[key][sl] = value
        fixed[sl] = True
    return fixed


def observed_root(marks, contacts, camera, size, prior, rest, fallback):
    axes, origin, focal = camera
    def ray(point):
        u, v = (np.asarray(point[:2]) - size/2) / (focal*size[0])
        return axes @ np.array([u, 1., -v])
    foot = [ray(marks[str(j)]) for j in contacts if str(j) in marks]
    depths = [-origin[2]/q[2] for q in foot if q[2] < 0]
    if depths:
        depth = np.median(depths)
    elif prior is not None:
        depth = (prior[0] - origin) @ axes[:, 1]
    elif "0" in marks and "9" in marks:
        delta = np.linalg.norm(ray(marks["9"])-ray(marks["0"]))
        depth = np.linalg.norm(rest[9]-rest[0]) / max(delta, 1e-8)
    else:
        return fallback
    if "0" in marks:
        return origin + depth * ray(marks["0"])
    if prior is not None:
        return prior[0].copy()
    return fallback


def camera_at_cut(history, row, axes, origin, focal, size):
    """Resect the new view against the ongoing step, keeping the floor horizon fixed."""
    points, pixels = [], []
    for actor, (recent, previous_status) in history.items():
        marks = row["actors"].get(str(actor), {})
        for j in (0, 2, 3, 5, 6, 9, 10, 11, 14, 17, 18, 31, 33, 38, 40):
            if not previous_status[j] or str(j) not in marks:
                continue
            path = recent[:, j].astype(float)
            if not np.isfinite(path[-1]).all():
                continue
            missing = np.flatnonzero(~np.isfinite(path).all(axis=1))
            if len(missing):
                path = path[missing[-1]+1:]
            velocity = np.median(np.diff(path, axis=0), axis=0) if len(path)>1 else 0.
            points.append(path[-1]+velocity)
            pixels.append(marks[str(j)][:2])
    if len(points)<4 or np.linalg.matrix_rank(np.asarray(points)-np.mean(points, axis=0))<2:
        raise ValueError("촬영 전환 양쪽에서 같은 몸통과 다리의 위치를 구분할 관측이 필요합니다.")
    points, pixels = np.asarray(points), np.asarray(pixels)
    def error(params):
        camera_axes = Rotation.from_euler("z", params[0]).as_matrix() @ axes
        local = (points-params[1:]) @ camera_axes
        xy = local[:, [0, 2]] / np.maximum(local[:, 1:2], .05)
        projected = xy * [1, -1] * focal * size[0] + size/2
        return (projected-pixels).ravel()
    fit = least_squares(error, np.r_[0.,origin], loss="soft_l1", f_scale=5.)
    if not fit.success or np.linalg.matrix_rank(fit.jac)<4 or fit.x[3]<=0:
        raise ValueError("공연의 관측으로 새 시점의 위치를 정할 수 없습니다.")
    return Rotation.from_euler("z",fit.x[0]).as_matrix(), fit.x[1:]
