"""Fit the knee and ankle over a shot with fixed lengths and observed shoe rays."""

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.sparse.linalg import spsolve

from anatomy import FEET, REST
from limb_fit import unit
from screenfit import project


def shoe_offsets(data, raw, ankle, foot, fps, tracks, begin, headings):
    """Denoise one rigid foot orientation, keeping its original dimensions."""
    rel = raw[:, foot] - raw[:, ankle, None]
    front = unit(rel[:, 1] - rel[:, 0])
    up = unit(np.cross(front, rel[:, 3] - rel[:, 2]))
    side = np.cross(up, front)
    basis = np.stack([front, side, up], axis=-1)
    rest = REST[foot] - REST[ankle]
    f = unit(rest[1] - rest[0])
    z = unit(np.cross(f, rest[3] - rest[2]))
    template = rest @ np.stack((f, np.cross(z, f), z), axis=1)
    size_ratio = np.median(
        np.linalg.norm(rel[:, 1] - rel[:, 0], axis=1)
    ) / np.linalg.norm(rest[1] - rest[0])
    local = np.broadcast_to(template * size_ratio, rel.shape)
    # A traced screen direction supplies weak yaw evidence. In a grounded
    # interval it favors the camera-right/left half-plane, with no depth claim.
    by_frame = {}
    for feature, i, xy, floor, direct in tracks:
        by_frame.setdefault(i, {})[feature] = np.asarray(xy)
    measured = {}
    for i, points in by_frame.items():
        distal = points.get("tip", points.get("ball"))
        if "heel" in points and distal is not None:
            delta = distal - points["heel"]
            if np.linalg.norm(delta) > 1.0:
                measured[i] = unit(delta)
    orient = {}
    for i, points in by_frame.items():
        if i in measured:
            orient[i] = measured[i]
        elif i in headings:
            orient[i] = np.array([headings[i], 0.0])
        else:
            continue
    for t, direction in orient.items():
        if begin <= t < begin + len(raw) and np.linalg.norm(direction) > 0:
            k = t - begin
            right = data["camera_axes"][t, :, 0].copy()
            right[2] = 0
            axes = data["camera_axes"][t]
            if t in measured:
                # Keep a plausible depth and align the long shoe axis with the
                # visible heel-to-front ray. A single point cannot set this angle.
                screen_dir = unit(direction[0] * axes[:, 0] - direction[1] * axes[:, 2])
                depth = np.clip(front[k] @ axes[:, 1], -0.55, 0.55)
                fwd = unit(screen_dir * np.sqrt(1 - depth**2) + depth * axes[:, 1])
            else:
                fwd = unit(front[k] + 2 * direction[0] * unit(right))
            grounded = any(i == t and state for _, i, _, state, _ in tracks)
            if grounded or t not in measured:
                fwd[2] = 0
            fwd = unit(fwd)
            normal = np.array([0.0, 0.0, np.sign(z[2]) or 1.0])
            transverse = unit(np.cross(normal, fwd))
            basis[k] = np.stack((fwd, transverse, np.cross(fwd, transverse)), axis=-1)
    width = max(1, round(fps * 0.09)) * 2 + 1
    robust = median_filter(basis, size=(width, 1, 1), mode="nearest")
    average = gaussian_filter1d(robust, max(0.5, fps * 0.07), axis=0, mode="nearest")
    # On stationary support a lone toe does not identify changing yaw. Use
    # a common orientation unless another observed sole point shows a pivot.
    grounded = {}
    for feature, i, xy, floor, direct in tracks:
        if floor:
            grounded.setdefault(feature, {})[i - begin] = xy
    for points in grounded.values():
        times = np.array(sorted(points))
        if len(times) < 2:
            continue
        speeds = np.linalg.norm(np.diff([points[i] for i in times], axis=0), axis=1)
        resolution = data["size"][0] / 1920.0
        splits = (np.diff(times) != 1) | (speeds > 1.5 * resolution * 24.0 / fps)
        for ids in np.split(times, np.flatnonzero(splits) + 1):
            if len(ids) < max(3, round(fps * 0.3)):
                continue
            # Evidence from a second visible point can reveal a turn about
            # a planted toe even if the toe itself stays still.
            rotates = False
            for feature in ("tip", "ball", "heel"):
                xy = np.array(
                    [
                        p
                        for f, t, p, _, _ in tracks
                        if f == feature and ids[0] <= t - begin <= ids[-1]
                    ]
                )
                if len(xy) > 1 and np.linalg.norm(np.ptp(xy, axis=0)) > 6 * resolution:
                    rotates = True
                    break
            if not rotates:
                average[ids] = np.median(average[ids], axis=0)
    average = gaussian_filter1d(average, max(0.5, fps * 0.06), axis=0, mode="nearest")
    u, _, v = np.linalg.svd(average)
    u[:, :, -1] *= np.linalg.det(u @ v)[:, None]
    return np.einsum("nfj,nkj->nfk", local, u @ v)


def length_rows(vectors, frame, joint, count):
    row = np.repeat(np.arange(count), 3)
    cols = (frame[:, None] * 6 + joint * 3 + np.arange(3)).ravel()
    return sparse.coo_matrix(
        (unit(vectors).ravel(), (row, cols)), shape=(count, count * 6)
    ).tocsr()


def solve_sequence(data, raw, slot, side, begin, tracks, fps, headings, pages):
    hip, knee, ankle = ((4, 5, 6), (1, 2, 3))[side]
    foot = list(FEET[side])
    count = len(raw)
    frame = np.arange(count)
    hip_xyz = raw[:, hip]
    original = raw[:, [knee, ankle]]
    estimate = original.copy()
    lengths = np.linalg.norm(np.diff(raw[:, [hip, knee, ankle]], axis=1), axis=-1)
    scale = max(1e-3, np.median(lengths.sum(axis=1)))
    offsets = shoe_offsets(data, raw, ankle, foot, fps, tracks, begin, headings)
    # Observation equations for the feature on a camera ray. Outline marks
    # constrain only image position. Confirmed ground supplies the third axis.
    terms = []
    for feature, j, xy, floor, direct in tracks:
        k = j - begin
        offset = offsets[k, {"heel": 0, "ball": 1}.get(feature, 0)]
        if feature == "tip":
            offset = offsets[k, 2:].mean(axis=0)
        origin, axes = data["camera_origin"][j], data["camera_axes"][j]
        uv = (xy - data["size"] / 2) / (data["focal"][j] * data["size"][0])
        directions = [axes[:, 0] - uv[0] * axes[:, 1], axes[:, 2] + uv[1] * axes[:, 1]]
        for vec in directions:
            terms.append(
                (
                    k,
                    1,
                    vec,
                    vec @ (origin - offset),
                    (0.0018 if direct else 0.0028) * scale,
                )
            )
        if floor:
            terms.append((k, 1, np.array([0.0, 0.0, 1.0]), -offset[2], 0.005 * scale))
    # Independently marked knees and ankles still constrain the image, including
    # on the other leg. Robust residuals admit labeling mistakes and occlusion.
    for k in range(count):
        i = k + begin
        for column, joint in enumerate((knee, ankle)):
            if data["landmark_origin"][i, slot, joint] != 1:
                continue
            xy = data["observed_px"][i, slot, joint]
            if not np.isfinite(xy).all():
                continue
            origin = data["camera_origin"][i]
            axes = data["camera_axes"][i]
            uv = (xy - data["size"] / 2) / (data["focal"][i] * data["size"][0])
            for vec in [
                axes[:, 0] - uv[0] * axes[:, 1],
                axes[:, 2] + uv[1] * axes[:, 1],
            ]:
                terms.append((k, column, vec, vec @ origin, 0.035 * scale))
        if pages is not None:
            support = set(
                pages[i].get("floor_contacts", {}).get(str(data["actor_ids"][slot]), ())
            )
            for fj, ind in enumerate(foot):
                if ind in support:
                    terms.append(
                        (
                            k,
                            1,
                            np.array([0.0, 0.0, 1.0]),
                            -offsets[k, fj, 2],
                            0.008 * scale,
                        )
                    )
    if terms:
        indices, columns, directions, targets, sigma = map(np.asarray, zip(*terms))
        cols = indices[:, None] * 6 + columns[:, None] * 3 + np.arange(3)
        constraints = sparse.coo_matrix(
            (
                (directions / sigma[:, None]).ravel(),
                (np.repeat(np.arange(len(indices)), 3), cols.ravel()),
            ),
            shape=(len(indices), count * 6),
        ).tocsr()
        targets = targets / sigma
    # Penalty on acceleration in body lengths per second squared. This keeps
    # real travel and turns while isolated jumps carry little position weight.
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(count - 2, count))
    diff = sparse.kron(d2, sparse.eye(6), format="csr") * (fps**2 / (3.0 * scale))
    H = diff.T @ diff
    # A visible section of shin constrains both endpoints. Its marked points
    # lie along the segment and do not identify either anatomical joint.
    line_rows, line_cols, line_vals, line_targets = [], [], [], []
    for k in range(count):
        i = begin + k
        if pages is None:
            continue
        actor = str(data["actor_ids"][slot])
        lines = pages[i].get("limb_centerlines", {}).get(actor, [])
        for line in lines:
            if line["joints"] != [knee, ankle]:
                continue
            origin, axes = data["camera_origin"][i], data["camera_axes"][i]
            focal = data["focal"][i] * data["size"][0]
            local = (original[k] - origin) @ axes
            if np.min(local[:, 1]) <= 0:
                continue
            screen = (
                local[:, [0, 2]] * [1, -1] / local[:, 1, None] * focal
                + data["size"] / 2
            )
            tangent = screen[1] - screen[0]
            for point in np.array(line["xy"]):
                frac = np.clip(
                    (point - screen[0]) @ tangent / max(1.0, tangent @ tangent), 0, 1
                )
                weights = np.array([1 - frac, frac]) / local[:, 1]
                weights /= weights.sum()
                uv = (point - data["size"] / 2) / focal
                sigma = (
                    max(1.0, line.get("sigma_px", 12)) * np.mean(local[:, 1]) / focal
                )
                for vec in (
                    axes[:, 0] - uv[0] * axes[:, 1],
                    axes[:, 2] + uv[1] * axes[:, 1],
                ):
                    line_rows.extend([len(line_targets)] * 6)
                    line_cols.extend(k * 6 + np.arange(6))
                    line_vals.extend((weights[:, None] * vec / sigma).ravel())
                    line_targets.append(vec @ origin / sigma)
    if line_targets:
        line_matrix = sparse.coo_matrix(
            (line_vals, (line_rows, line_cols)), shape=(len(line_targets), count * 6)
        ).tocsr()
    for _ in range(12):
        prior_error = np.linalg.norm(estimate - original, axis=2)
        precision = np.repeat(
            (
                np.minimum(1.0, 0.06 * scale / np.maximum(prior_error, 1e-9))
                / (0.035 * scale) ** 2
            ).ravel(),
            3,
        )
        mat = H + sparse.diags(precision)
        rhs = -H @ estimate.ravel() + precision * (original - estimate).ravel()
        upper = estimate[:, 0] - hip_xyz
        lower = estimate[:, 1] - estimate[:, 0]
        for vec, J, reference in (
            (upper, length_rows(upper, frame, 0, count), lengths[:, 0]),
            (
                lower,
                length_rows(lower, frame, 1, count)
                - length_rows(lower, frame, 0, count),
                lengths[:, 1],
            ),
        ):
            weight = 1 / (0.002 * scale) ** 2
            mat = mat + (J.T @ J) * weight
            rhs += weight * (J.T @ (reference - np.linalg.norm(vec, axis=1)))
        if line_targets:
            residual = np.asarray(line_targets) - line_matrix @ estimate.ravel()
            weighted = line_matrix.T @ sparse.diags(
                np.minimum(1.0, 2.0 / np.maximum(abs(residual), 1e-7))
            )
            mat = mat + weighted @ line_matrix
            rhs += weighted @ residual
        if terms:
            err = targets - constraints @ estimate.ravel()
            weight = np.minimum(1.0, 4 / np.maximum(abs(err), 1e-7))
            weighted = constraints.T @ sparse.diags(weight)
            mat = mat + weighted @ constraints
            rhs += weighted @ err
        step = spsolve(mat.tocsc(), rhs).reshape(estimate.shape)
        estimate += step * 0.75
        if np.abs(step).max() < 0.0002 * scale:
            break
    # Normalize segments in their solved directions. An independent projection
    # of the knee onto a near-straight IK circle can flip its bend plane.
    mid = hip_xyz + lengths[:, 0, None] * unit(estimate[:, 0] - hip_xyz)
    tip = mid + lengths[:, 1, None] * unit(estimate[:, 1] - estimate[:, 0])
    raw[:, knee], raw[:, ankle] = mid, tip
    raw[:, foot] = tip[:, None] + offsets


def group_tracks(data, tracks, labels):
    groups = {}
    headings = {}
    for (actor, shot, track, feature), points in tracks.items():
        slot = list(data["actor_ids"]).index(actor)
        side = labels[(actor, shot, track)]
        group = groups.setdefault((slot, shot), [[], []])
        for i, item in points.items():
            if item.get("direction") and item["state"] != "lifted":
                headings.setdefault((slot, side), {})[i] = np.sign(item["direction"][0])
            group[side].append(
                (
                    feature,
                    i,
                    item["xy"],
                    item["state"] == "floor",
                    item["method"] == "direct",
                )
            )
    return groups, headings


def fit_leg_sequences(data, tracks, pages, labels):
    if not tracks:
        return data
    body = data["xyz"].copy()
    fps = float(data["fps"])
    groups, headings = group_tracks(data, tracks, labels)
    for slot in range(body.shape[1]):
        for shot, stop in zip(data["cuts"], [*data["cuts"][1:], len(body)]):
            direct = data["landmark_origin"][shot:stop, slot][:, [2, 3, 5, 6]] == 1
            if direct.any() or any(key[0] == slot for key in groups):
                groups.setdefault((slot, int(shot)), [[], []])

    for (slot, lo), sides in groups.items():
        hi = min({i for s, i in groups if s == slot and i > lo} | {len(body)})
        for side, terms in enumerate(sides):
            joints = [*(((4, 5, 6), (1, 2, 3))[side]), *FEET[side]]
            valid = np.isfinite(body[lo:hi, slot][:, joints]).all(axis=(1, 2))
            edges = np.flatnonzero(np.diff(np.r_[False, valid, False])) + lo
            for start, end in edges.reshape(-1, 2):
                if end - start < 3:
                    continue
                raw = body[start:end, slot].astype(float)
                solve_sequence(
                    data,
                    raw,
                    slot,
                    side,
                    start,
                    [t for t in terms if start <= t[1] < end],
                    fps,
                    headings.get((slot, side), {}),
                    pages,
                )
                body[start:end, slot] = raw
    px, _ = project(data, body)
    return dict(data, xyz=body, projected_px=px.astype("f4"))
