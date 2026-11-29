"""Fit connected limbs to image rays over each uninterrupted performer track."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from bend_candidates import choose_path, observation_reliability
from direct_frame_pose import CHAINS, CONTOUR_ERROR_PX, VISIBLE_ERROR_PX
from knee_trajectory import joint_locked
from limb_fit import solve_limb
from screenfit import project


def surface_constraints(page, actor, chain, surface):
    """Keep previously fitted interaction geometry when a partner or outline uses it."""
    key = str(actor)
    points = {chain[1], chain[2], *surface}
    support = set(page.get("floor_contacts", {}).get(key, ())) & set(surface)
    regions = [
        entry
        for field in ("occlusions", "landmark_bounds")
        for entry in page.get(field, {}).get(key, ())
    ]
    anchored = any(points.intersection(entry["joints"]) for entry in regions)
    for link in page.get("links", ()):
        for field in ("hands", "inferred_hands", "surface", "inferred_surface"):
            for who, joint in link.get(field, ()):
                if who == actor and isinstance(joint, int) and joint in points:
                    anchored = True
    without_edges = {k: v for k, v in page.items() if k != "limb_contours"}
    for joint in points - support:
        if joint_locked(without_edges, actor, joint, preserve_visible=True):
            anchored = True
    for field in ("limb_centerlines", "limb_contours"):
        anchored |= any(
            points.intersection(entry["joints"])
            and list(entry["joints"]) != list(chain[1:])
            for entry in page.get(field, {}).get(key, ())
        )
    side = "left" if chain[0] == 4 else "right" if chain[0] == 1 else None
    anchored |= any(
        row["side"] == side for row in page.get("toe_outlines", {}).get(key, ())
    )
    return anchored, bool(support)


def solve_track(data, body, frames, slot, chain, surface, held, support, pages):
    """Unknowns are the 3D middle and end joint together, relative to hip or shoulder."""
    base, mid, tip = chain
    source = body[frames, slot].astype(float)
    root = source[:, base]
    initial = source[:, [mid, tip]] - root[:, None]
    n = len(source)
    if n < 3:
        return
    observed = data["observed_px"][frames, slot]
    status = data["status"][frames, slot]
    provenance = data["landmark_origin"][frames, slot]
    cam = data["camera_axes"][frames]
    camera_origin = data["camera_origin"][frames]
    focal_px = data["focal"][frames] * data["size"][0]
    bone = np.linalg.norm(np.diff(source[:, list(chain)], axis=1), axis=2)
    reach = np.median(bone.sum(axis=1))
    fps = float(data["fps"])
    if not np.isfinite(reach) or reach <= 0:
        return
    # A weak 3D prior retains depth and bend direction when the image is ambiguous.
    prior = 1 / (0.16 * reach)
    identity = sparse.eye(6 * n, format="csr")
    matrices = [prior * identity]
    rhs = [prior * initial.ravel()]
    # Acceleration, unlike displacement, does not penalize a constant-speed step.
    diff = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    accel = sparse.kron(diff, sparse.eye(6), format="csr") * (fps**2 / (12 * reach))
    matrices.append(accel)
    rhs.append(np.zeros(accel.shape[0]))
    indices = np.arange(n * 6).reshape(n, 2, 3)
    for joint in (mid, tip, *surface):
        # Palm and shoe observations constrain the end joint with their fitted rigid offset.
        end = 0 if joint == mid else 1
        valid = (status[:, joint] > 0) & np.isin(provenance[:, joint], (1, 2))
        valid &= np.isfinite(observed[:, joint]).all(axis=1)
        t = np.flatnonzero(valid)
        if not len(t):
            continue
        norm_xy = (observed[t, joint] - data["size"] / 2) / focal_px[t, None] * [1, -1]
        ray_planes = (
            cam[t][:, :, [0, 2]].transpose(0, 2, 1)
            - norm_xy[:, :, None] * cam[t, None, :, 1]
        )
        offset = source[t, joint] - source[t, (mid, tip)[end]]
        depth = np.sum((source[t, joint] - camera_origin[t]) * cam[t, :, 1], axis=1)
        sigma_px = np.where(status[t, joint] == 1, VISIBLE_ERROR_PX, CONTOUR_ERROR_PX)
        sigma_px *= np.where(provenance[t, joint] == 2, 2.0, 1.0)
        uncertainty = np.where(
            status[:, joint] == 1, VISIBLE_ERROR_PX, CONTOUR_ERROR_PX
        )
        confidence = observation_reliability(
            observed[:, joint],
            valid,
            data["projected_px"][frames, slot, joint],
            uncertainty,
        )
        scale = (
            np.sqrt(confidence[t]) * focal_px[t] / (np.maximum(depth, 0.05) * sigma_px)
        )
        rays = ray_planes * scale[:, None, None]
        rows = np.repeat(np.arange(2 * len(t)), 3)
        cols = np.broadcast_to(indices[t, end, None, :], rays.shape)
        matrices.append(
            sparse.coo_matrix(
                (rays.ravel(), (rows, cols.ravel())), shape=(2 * len(t), n * 6)
            )
        )
        rhs.append(
            np.einsum("tij,tj->ti", rays, camera_origin[t] - root[t] - offset).ravel()
        )
    locks = np.broadcast_to(held[:, None, None], (n, 2, 3)).copy()
    locks[:, 1, 2] |= support
    fixed = np.flatnonzero(locks.ravel())
    if fixed.size:
        weight = 1 / (0.0005 * reach)
        matrices.append(identity[fixed] * weight)
        rhs.append(initial.ravel()[fixed] * weight)
    linear = sparse.vstack(matrices, format="csr")
    normal = linear.T @ linear
    target = linear.T @ np.concatenate(rhs)
    estimate = initial.copy()
    rows = np.arange(2 * n).reshape(n, 2)
    # Linearize both fixed-length constraints together, then snap to the exact linkage.
    weight = 1 / (0.002 * reach)
    for _ in range(8):
        vectors = np.stack((estimate[:, 0], estimate[:, 1] - estimate[:, 0]), axis=1)
        lengths = np.linalg.norm(vectors, axis=2)
        directions = vectors / np.maximum(lengths[:, :, None], 1e-8)
        values = np.concatenate(
            (directions[:, 0], -directions[:, 1], directions[:, 1]), axis=1
        )
        rr = np.repeat(rows[:, [0, 1, 1]], 3, axis=1)
        cc = indices[:, [0, 0, 1]].reshape(n, 9)
        jac = sparse.coo_matrix(
            ((values * weight).ravel(), (rr.ravel(), cc.ravel())), shape=(n * 2, n * 6)
        ).tocsr()
        change = spsolve(
            (normal + jac.T @ jac).tocsc(),
            target
            - normal @ estimate.ravel()
            + jac.T @ ((bone - lengths).ravel() * weight),
        )
        estimate += change.reshape(n, 2, 3)
        if np.max(np.abs(change)) < reach * 0.0001:
            break
    dest = root + estimate[:, 1]
    dest[support, 2] = source[support, tip, 2]
    result = source.copy()
    solve_limb(result, chain, dest, list(surface), bend=root + estimate[:, 0])
    # A grounded endpoint must remain reachable after exact-length projection.
    keep = ~held & (~support | (np.abs(result[:, tip, 2] - dest[:, 2]) < 0.0001))
    result[~keep] = source[~keep]
    selected = choose_path(source, result, data, frames, slot, chain, surface, pages)
    for j, joint in enumerate((mid, tip, *surface)):
        body[frames, slot, joint] = selected[:, j]


def fit_articulated_tracks(data, pages):
    body = data["xyz"].copy()
    cuts = np.r_[data["cuts"], len(body)]
    for slot, actor in enumerate(data["actor_ids"]):
        for base, mid, tip, surface in CHAINS:
            chain = (base, mid, tip)
            held, support = np.array(
                [surface_constraints(p, actor, chain, surface) for p in pages],
                dtype=bool,
            ).T
            valid = np.isfinite(body[:, slot, [*chain, *surface]]).all(axis=(1, 2))
            for lo, hi in zip(cuts, cuts[1:]):
                edges = np.flatnonzero(np.diff(np.r_[False, valid[lo:hi], False])) + lo
                for start, end in edges.reshape(-1, 2):
                    frames = slice(start, end)
                    solve_track(
                        data,
                        body,
                        frames,
                        slot,
                        chain,
                        surface,
                        held[frames],
                        support[frames],
                        pages[frames],
                    )
    xy, _ = project(data, body)
    return dict(data, xyz=body, projected_px=xy.astype("f4"))
