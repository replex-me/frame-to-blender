"""Reconcile an articulated leg's motion across consecutive frames."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import distance_transform_edt

from bend_candidates import observation_reliability

import anatomy as A
from limb_fit import solve_limb
from screenfit import project
from trajectories import smooth


def source_guided_screen(data, slot, joint, lo, hi):
    """Combine observed positions, reliable image displacement and acceleration."""
    screen = data["projected_px"][lo:hi, slot, joint].astype(float)
    observed = data["observed_px"][lo:hi, slot, joint].astype(float)
    status = data["status"][lo:hi, slot, joint]
    origin = data["landmark_origin"][lo:hi, slot, joint]
    valid = (status > 0) & np.isin(origin, (1, 2)) & np.isfinite(observed).all(axis=1)
    sigma = np.where(status == 1, 5.0, 17.0) * np.where(origin == 2, 2.0, 1.0)
    confidence = observation_reliability(observed, valid, screen, sigma)
    point_weight = np.where(valid, confidence / sigma**2, 0.0)
    count = hi - lo
    # Each position retains a weak connection to the fitted pose.
    identity = sparse.eye(count, format="csr")
    acceleration = sparse.diags(
        [1.0, -2.0, 1.0], [0, 1, 2], shape=(count - 2, count), format="csr"
    )
    first = sparse.diags([-1.0, 1.0], [0, 1], shape=(count - 1, count), format="csr")
    flow = data.get("source_flow_px")
    if flow is None:
        displacement = np.zeros((count - 1, 2))
        flow_weight = np.zeros(count - 1)
    else:
        displacement = flow[lo + 1 : hi, slot, joint].astype(float)
        flow_valid = np.isfinite(displacement).all(axis=1)
        flow_weight = np.where(flow_valid, 1 / 6.0**2, 0.0)
        displacement = np.nan_to_num(displacement)
    point = sparse.diags(point_weight)
    flow_matrix = sparse.diags(flow_weight)
    matrix = (
        identity / 18.0**2
        + point
        + first.T @ flow_matrix @ first
        + acceleration.T @ acceleration / 6.0**2
    )
    rhs = screen / 18.0**2 + point_weight[:, None] * np.nan_to_num(observed)
    rhs += first.T @ (flow_weight[:, None] * displacement)
    return np.column_stack([spsolve(matrix.tocsc(), rhs[:, i]) for i in range(2)])


def camera_ray_offset(data, frame_slice, points, target):
    origin = data["camera_origin"][frame_slice]
    axes = data["camera_axes"][frame_slice]
    local = np.einsum("ni,nij->nj", points - origin, axes)
    scale = data["focal"][frame_slice] * data["size"][0]
    desired = (target - data["size"] / 2) * [1.0, -1.0] / scale[:, None]
    local[:, 0] = desired[:, 0] * local[:, 1]
    local[:, 2] = desired[:, 1] * local[:, 1]
    return origin + np.einsum("ni,nji->nj", local, axes)


def reconcile_legs(data, pages, seconds=0.10):
    """Smooth limb endpoints and bend guides, retaining per-frame bone lengths.

    Screen observations receive higher weight. A contact retains the fitted sole
    height and blends its horizontal position toward the contact interval only
    while the source image indicates little motion.
    """
    xyz = data["xyz"].astype(float)
    output = xyz.copy()
    fps = float(data["fps"])
    cuts = np.r_[data["cuts"], len(xyz)]
    source_flow = data.get("source_flow_px")
    actors = data.get("actor_ids", np.arange(xyz.shape[1]))
    for slot, actor in enumerate(actors):
        for (hip, knee, ankle), foot in (
            ((4, 5, 6), A.FEET[0]),
            ((1, 2, 3), A.FEET[1]),
        ):
            status = data["status"][:, slot, [knee, ankle]]
            provenance = data["landmark_origin"][:, slot, [knee, ankle]]
            weights = np.where(status == 1, 2.5, np.where(status == 2, 1.4, 0.4))
            weights = np.where(np.isin(provenance, (3, 4)), 0.4, weights)
            contact = np.array(
                [
                    bool(
                        set(p.get("floor_contacts", {}).get(str(actor), ())) & set(foot)
                    )
                    for p in pages
                ]
            )
            valid = np.isfinite(xyz[:, slot, [hip, knee, ankle, *foot]]).all(
                axis=(1, 2)
            )
            for start, stop in zip(cuts, cuts[1:]):
                spans = (
                    np.flatnonzero(np.diff(np.r_[False, valid[start:stop], False]))
                    + start
                )
                for lo, hi in spans.reshape(-1, 2):
                    if hi - lo < 3:
                        continue
                    pose = output[lo:hi, slot].copy()
                    raw = xyz[lo:hi, slot]
                    ankle_target = smooth(
                        raw[:, ankle], weights[lo:hi, 1], fps, seconds
                    )
                    knee_target = smooth(
                        raw[:, knee] - raw[:, hip], weights[lo:hi, 0], fps, seconds
                    )
                    knee_target += raw[:, hip]
                    if "observed_px" in data:
                        frames = slice(lo, hi)
                        ankle_screen = source_guided_screen(data, slot, ankle, lo, hi)
                        knee_screen = source_guided_screen(data, slot, knee, lo, hi)
                        ankle_target = camera_ray_offset(
                            data, frames, ankle_target, ankle_screen
                        )
                        knee_target = camera_ray_offset(
                            data, frames, knee_target, knee_screen
                        )
                    planted = contact[lo:hi]
                    ankle_target[planted, 2] = raw[planted, ankle, 2]
                    if source_flow is not None:
                        flow = source_flow[lo:hi, slot, ankle]
                        reliable = np.isfinite(flow).all(axis=1)
                        low_motion = reliable & (
                            np.linalg.norm(np.nan_to_num(flow), axis=1) < 2.0
                        )
                        stable = planted & low_motion
                        edges = np.flatnonzero(np.diff(np.r_[False, stable, False]))
                        for a, b in edges.reshape(-1, 2):
                            if b - a >= 3:
                                ankle_target[a:b, :2] = np.median(
                                    raw[a:b, ankle, :2], axis=0
                                )
                    solve_limb(
                        pose,
                        (hip, knee, ankle),
                        ankle_target,
                        list(foot),
                        bend=knee_target,
                    )
                    # No direct observation resolves hidden depth. Blend back
                    # into the original estimate across an entire unobserved run.
                    if "observed_px" in data:
                        evidence = (data["status"][lo:hi, slot, knee] > 0) & (
                            data["status"][lo:hi, slot, ankle] > 0
                        )
                        distance = distance_transform_edt(evidence)
                        blend = np.clip(distance / max(1, fps * 0.18), 0.0, 1.0)
                        blend[~evidence] = 0.0
                        desired_tip = (
                            raw[:, ankle]
                            + (pose[:, ankle] - raw[:, ankle]) * blend[:, None]
                        )
                        desired_mid = (
                            raw[:, knee]
                            + (pose[:, knee] - raw[:, knee]) * blend[:, None]
                        )
                        pose = raw.copy()
                        solve_limb(
                            pose,
                            (hip, knee, ankle),
                            desired_tip,
                            list(foot),
                            bend=desired_mid,
                        )
                        pose[~evidence] = raw[~evidence]
                    # Exact-length projection may make the original contact height
                    # unreachable from the smoothed endpoint. Keep the original fit.
                    failed = planted & (
                        np.abs(pose[:, ankle, 2] - raw[:, ankle, 2]) > 1e-4
                    )
                    pose[failed] = raw[failed]
                    output[lo:hi, slot, [knee, ankle, *foot]] = pose[
                        :, [knee, ankle, *foot]
                    ]
    px, _ = project(data, output)
    return dict(data, xyz=output.astype("f4"), projected_px=px.astype("f4"))
