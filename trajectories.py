"""Temporally reconcile a fitted rig in world space, preserving lengths and observed contacts."""

import numpy as np
from scipy.linalg import solveh_banded
import anatomy as A
from limb_fit import solve_limb


def smooth(points, weights, fps, seconds):
    count = len(points)
    if count < 3:
        return points.copy()
    # Solve a confidence-weighted least-squares problem with second differences.
    one = np.ones(count - 2)
    main = np.convolve(one, [1, 4, 1])
    near = np.convolve(one, [-2, -2])
    penalty = (fps * seconds) ** 4
    band = np.zeros((3, count))
    band[1, :-1] = penalty * near
    band[2, :-2] = penalty
    w = weights.copy()
    for _ in range(2):
        band[0] = w + penalty * main
        result = solveh_banded(band, w[:, None] * points, lower=True)
        residual = np.linalg.norm(points - result, axis=1)
        # An isolated large displacement has diminishing influence; a sustained change
        # moves the local trajectory and remains supported by neighbouring measurements.
        typical = max(0.01, 2.5 * np.median(residual))
        w = weights * np.minimum(1.0, typical / np.maximum(residual, 1e-8))
    return result


def order():
    def height(j):
        return 0 if j == 0 else 1 + height(A.PARENT[j])

    return sorted(range(1, len(A.NAMES)), key=height)


def adjust_limb(body, chain, children, target):
    solve_limb(body, chain, target, list(children))


def reconcile(data, pages):
    xyz = data["xyz"].astype(float)
    out = xyz.copy()
    fps = float(data["fps"])
    direct = data["status"]
    cuts = np.r_[data["cuts"], len(xyz)]
    for a in range(xyz.shape[1]):
        for begin, end in zip(cuts, cuts[1:]):
            active = np.isfinite(xyz[begin:end, a, 0, 0])
            edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
            for lo, hi in edges.reshape(-1, 2) + begin:
                x = xyz[lo:hi, a]
                w = np.where(
                    direct[lo:hi, a] == 1,
                    4.0,
                    np.where(direct[lo:hi, a] == 2, 1.0, 0.15),
                )
                root_w = np.mean(w[:, [0, 1, 4, 9, 11, 14]], axis=1)
                root = smooth(x[:, 0], root_w, fps, 0.085)
                y = out[lo:hi, a]
                y[:, 0] = root
                rel = x - x[:, :1]
                suggested = np.stack(
                    [
                        smooth(rel[:, j], w[:, j], fps, 0.062)
                        for j in range(len(A.NAMES))
                    ],
                    axis=1,
                )
                for child in order():
                    parent = A.PARENT[child]
                    edge = suggested[:, child] - suggested[:, parent]
                    length = np.linalg.norm(x[:, child] - x[:, parent], axis=1)
                    norm = np.linalg.norm(edge, axis=1)
                    valid = norm > 1e-7
                    edge[valid] *= (length[valid] / norm[valid])[:, None]
                    edge[~valid] = x[~valid, child] - x[~valid, parent]
                    y[:, child] = y[:, parent] + edge
                # Resolve reach after the rigid tree projection, using the bend plane
                # already fitted to the evidence on the segment.
                for chain, surface in [
                    ((11, 12, 13), A.PALMS[0]),
                    ((14, 15, 16), A.PALMS[1]),
                    ((4, 5, 6), A.FEET[0]),
                    ((1, 2, 3), A.FEET[1]),
                ]:
                    tip = chain[-1]
                    target = root + suggested[:, tip]
                    adjust_limb(y, chain, surface, target)
    enforce_contacts(out, xyz, pages)
    camera = (out - data["camera_origin"][:, None, None, :])[:, :, :, None, :] @ data[
        "camera_axes"
    ][:, None, None]
    camera = camera[..., 0, :]
    px = (
        camera[..., [0, 2]]
        / np.maximum(camera[..., 1:2], 0.05)
        * [1, -1]
        * (data["size"][0] * data["focal"][:, None, None, None])
        + data["size"] / 2
    )
    return dict(data, xyz=out.astype("f4"), projected_px=px.astype("f4"))


def enforce_contacts(out, xyz, pages):
    for i, page in enumerate(pages):
        for key, foot in page.get("floor_contacts", {}).items():
            a = int(key)
            for chain, joints in [((4, 5, 6), A.FEET[0]), ((1, 2, 3), A.FEET[1])]:
                on = [j for j in joints if j in foot]
                if not on:
                    continue
                target = out[i, a, chain[-1]].copy()
                target[2] -= np.median(out[i, a, on, 2])
                adjust_limb(out[i : i + 1, a], chain, joints, target[None])
        for link in page.get("links", []):
            pair = link.get("hands", link.get("inferred_hands"))
            if not pair:
                continue
            (a, j), (b, k) = pair
            before = xyz[i, a, j] - xyz[i, b, k]
            if not np.isfinite(before).all():
                continue
            # A shared silhouette represents touching palm surfaces; allow the
            # separation between their centres up to their combined skin radius.
            width = np.linalg.norm(A.REST[j + 1] - A.REST[j]) + np.linalg.norm(
                A.REST[k + 1] - A.REST[k]
            )
            before *= min(1.0, width / max(1e-7, np.linalg.norm(before)))
            delta = out[i, a, j] - out[i, b, k] - before
            for who, palm, offset in ((a, j, -0.5 * delta), (b, k, 0.5 * delta)):
                side = 0 if palm == A.PALMS[0][0] else 1
                chain = ((11, 12, 13), (14, 15, 16))[side]
                target = out[i, who, chain[-1]] + offset
                adjust_limb(out[i : i + 1, who], chain, A.PALMS[side], target[None])
