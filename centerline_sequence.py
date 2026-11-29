"""Fit a measured limb shaft over time without moving its fixed endpoints."""

import numpy as np

from knee_trajectory import solve_bend_path
from direct_frame_pose import CHAINS
from screenfit import project


def fit_centerline_sequences(data, pages):
    body = data["xyz"].copy()
    cuts = np.r_[data["cuts"], len(body)]
    for slot, actor in enumerate(data["actor_ids"]):
        key = str(actor)
        for base, middle, end, surface in CHAINS:
            present = np.array(
                [
                    any(
                        entry["joints"] == [middle, end]
                        for entry in page.get("limb_centerlines", {}).get(key, ())
                    )
                    for page in pages
                ]
            )
            if not present.any():
                continue
            valid = np.isfinite(body[:, slot, [base, middle, end, *surface]]).all(
                axis=(1, 2)
            )
            for start, stop in zip(cuts, cuts[1:]):
                boundaries = (
                    np.flatnonzero(np.diff(np.r_[False, valid[start:stop], False]))
                    + start
                )
                for lo, hi in boundaries.reshape(-1, 2):
                    if hi - lo < 3 or not present[lo:hi].any():
                        continue
                    frames = slice(lo, hi)
                    source = body[frames, slot].astype(float)
                    selected, _ = solve_bend_path(
                        source,
                        (base, middle, end),
                        data,
                        frames,
                        slot,
                        pages[frames],
                        source[:, middle],
                        0.09,
                        False,
                    )
                    # Interpolate on the circle of fixed-length bends instead
                    # of averaging world-space joints. Suppress only local
                    # changes that add an impulse, with tapered boundaries.
                    root = source[:, base]
                    axis = source[:, end] - root
                    axis /= np.maximum(
                        np.linalg.norm(axis, axis=1, keepdims=True), 1e-9
                    )
                    offset = source[:, middle] - root
                    center = root + axis * np.sum(axis * offset, axis=1, keepdims=True)
                    original = source[:, middle] - center
                    candidate = selected - center
                    angle = np.arctan2(
                        np.sum(np.cross(original, candidate) * axis, axis=1),
                        np.sum(original * candidate, axis=1),
                    )
                    old_step = np.linalg.norm(
                        np.diff(source[:, middle], axis=0), axis=1
                    )
                    old_accel = np.linalg.norm(
                        np.diff(source[:, middle], n=2, axis=0), axis=1
                    )
                    alpha = np.ones(len(source))
                    margin = max(1, round(float(data["fps"]) * 0.2))
                    positions = np.arange(len(source))
                    for _ in range(25):
                        phase = angle * alpha
                        bend = (
                            center
                            + original * np.cos(phase)[:, None]
                            + np.cross(axis, original) * np.sin(phase)[:, None]
                        )
                        bad = np.zeros(len(source), dtype=bool)
                        step = np.linalg.norm(np.diff(bend, axis=0), axis=1)
                        accel = np.linalg.norm(np.diff(bend, n=2, axis=0), axis=1)
                        bad[1:] |= step > old_step + 0.005
                        bad[1:-1] |= accel > old_accel + 0.005
                        if not bad.any():
                            break
                        for point in np.flatnonzero(bad):
                            distance = np.clip(
                                (abs(positions - point) - 2) / margin, 0.0, 1.0
                            )
                            alpha = np.minimum(
                                alpha, 0.5 - 0.5 * np.cos(np.pi * distance)
                            )
                    else:
                        continue
                    body[frames, slot, middle] = bend
    projected, _ = project(data, body)
    return dict(data, xyz=body, projected_px=projected.astype("f4"))
