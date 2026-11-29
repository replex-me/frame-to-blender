"""Fit partner contact as smooth changes to both articulated arm trajectories."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr

import anatomy as A
from direct_frame_pose import contact_site, palm_edge_weights
from limb_fit import solve_limb
from screenfit import project


def fit_interaction_sequences(data, pages):
    from final_observations import filter_conflicting_hand_links

    body = data["xyz"].copy().astype(float)
    actor_ids = list(map(int, data["actor_ids"]))
    cuts = np.r_[data["cuts"], len(body)]
    # Each observation episode is solved with surrounding context. A local
    # inconsistency cannot cancel a separate interaction in the same shot.
    margin = max(1, round(float(data["fps"]) * 0.2))
    intervals = []
    for shot_start, shot_end in zip(cuts, cuts[1:]):
        frames = [
            frame
            for frame in range(shot_start, shot_end)
            if not pages[frame].get("interpolated")
            and any(
                "hands" in link or "surface" in link
                for link in pages[frame].get("links", ())
            )
        ]
        if not frames:
            continue
        start = previous = frames[0]
        for frame in frames[1:]:
            if frame - previous > 2 * margin + 1:
                intervals.append(
                    (
                        max(shot_start, start - margin),
                        min(shot_end, previous + margin + 1),
                    )
                )
                start = frame
            previous = frame
        intervals.append(
            (max(shot_start, start - margin), min(shot_end, previous + margin + 1))
        )
    rejected = []
    for lo, hi in intervals:
        contacts = []
        surfaces = []
        used = set()
        evidence_frames = {}
        for frame in range(lo, hi):
            if pages[frame].get("interpolated"):
                continue
            links, _ = filter_conflicting_hand_links(pages[frame])
            for link in links:
                if "surface" in link:
                    (actor, joint), (other, region) = link["surface"]
                    slot, partner = actor_ids.index(actor), actor_ids.index(other)
                    side = next(
                        (i for i, hand in enumerate(A.PALMS) if hand[0] == joint), None
                    )
                    if (
                        side is not None
                        and np.isfinite(body[frame, [slot, partner]]).all()
                    ):
                        surfaces.append((frame, slot, side, joint, partner, region))
                        used.add((slot, side))
                        evidence_frames.setdefault((slot, side), []).append(frame)
                    continue
                if "hands" not in link:
                    continue
                pair = []
                for actor, joint in link["hands"]:
                    slot = actor_ids.index(actor)
                    side = next(
                        (i for i, hand in enumerate(A.PALMS) if hand[0] == joint), None
                    )
                    if side is None or not np.isfinite(body[frame, slot]).all():
                        break
                    pair.append((slot, side, joint))
                if len(pair) == 2:
                    pixel = (
                        np.asarray(link["touch_xy"], float)
                        if "touch_xy" in link
                        else None
                    )
                    contacts.append((frame, pair, pixel))
                    used.update((slot, side) for slot, side, _ in pair)
                    for slot, side, _ in pair:
                        evidence_frames.setdefault((slot, side), []).append(frame)
        if not contacts and not surfaces:
            continue
        before = body[lo:hi].copy()
        margin = max(1, round(float(data["fps"]) * 0.2))
        active = {
            (frame, slot, side)
            for (slot, side), recorded in evidence_frames.items()
            for evidence in recorded
            for frame in range(
                max(lo, evidence - margin), min(hi, evidence + margin + 1)
            )
        }
        keys = [
            key for key in sorted(active) if np.isfinite(body[key[0], key[1]]).all()
        ]
        index = {key: i for i, key in enumerate(keys)}
        rows, cols, vals, target = [], [], [], []

        def equation(terms, value, sigma):
            if any(key not in index for key, _ in terms):
                return
            row = len(target)
            for key, vector in terms:
                for axis, coefficient in enumerate(vector):
                    if coefficient:
                        rows.append(row)
                        cols.append(3 * index[key] + axis)
                        vals.append(coefficient / sigma)
            target.append(value / sigma)

        for frame, slot, side in keys:
            key = (frame, slot, side)
            # A monocular image weakly constrains depth. Preserve the fitted
            # depth unless the partner contact supplies enough contrary evidence.
            equation([(key, data["camera_axes"][frame, :, 1])], 0.0, 0.04)
            for axis in range(3):
                unit = np.eye(3)[axis]
                equation([(key, unit)], 0.0, 0.12)
                prev, nxt = (frame - 1, slot, side), (frame + 1, slot, side)
                if prev in index and nxt in index:
                    equation(
                        [(prev, unit), (key, -2 * unit), (nxt, unit)],
                        0.0,
                        2.0 / float(data["fps"]) ** 2,
                    )
        # Observed wrists and palms anchor corrections to the same source pixels.
        origins = data.get("landmark_origin", np.where(data["status"] > 0, 1, 0))
        for frame, slot, side in keys:
            axes = data["camera_axes"][frame]
            origin = data["camera_origin"][frame]
            focal = data["focal"][frame] * data["size"][0]
            wrist = (13, 16)[side]
            for joint in (wrist, *A.PALMS[side]):
                status = data["status"][frame, slot, joint]
                source = origins[frame, slot, joint]
                pixel = data["observed_px"][frame, slot, joint]
                if not status or source not in (1, 2) or not np.isfinite(pixel).all():
                    continue
                point = body[frame, slot, joint]
                camera = (point - origin) @ axes
                normalized = (pixel - data["size"] / 2) / focal * [1, -1]
                sigma = (5.0 if status == 1 else 17.0) * (2.0 if source == 2 else 1.0)
                for dim, camera_axis in enumerate((0, 2)):
                    plane = axes[:, camera_axis] - normalized[dim] * axes[:, 1]
                    equation(
                        [((frame, slot, side), plane)],
                        -np.dot(point - origin, plane),
                        sigma * max(camera[1], 0.05) / focal,
                    )
        for frame, pair, pixel in contacts:
            axes = data["camera_axes"][frame]
            origin = data["camera_origin"][frame]
            focal = data["focal"][frame] * data["size"][0]

            def pixels(points):
                cam = (points - origin) @ axes
                return (
                    cam[..., [0, 2]] / np.maximum(cam[..., 1:2], 0.05) * focal * [1, -1]
                    + data["size"] / 2
                )

            edge = []
            for slot, side, joint in pair:
                pose = body[frame, slot]
                if pixel is None:
                    edge.append(pose[joint])
                else:
                    ids, weights = palm_edge_weights(
                        joint, pose, pixels, pixel - pixels(pose[joint]), axes[:, 1]
                    )
                    edge.append(weights @ pose[ids])
            first, second = edge
            key1 = (frame, pair[0][0], pair[0][1])
            key2 = (frame, pair[1][0], pair[1][1])
            gap = second - first
            if pixel is None:
                distance = np.linalg.norm(gap)
                # Observed palm centres can differ within the width of a grip.
                gap *= max(0.0, 1.0 - 0.035 / max(distance, 1e-9))
            for axis in range(3):
                unit = np.eye(3)[axis]
                equation([(key1, unit), (key2, -unit)], gap[axis], 0.015)
            if pixel is None:
                continue
            for key, point in ((key1, first), (key2, second)):
                camera = (point - origin) @ axes
                normalized = (pixel - data["size"] / 2) / focal * [1, -1]
                for dim, camera_axis in enumerate((0, 2)):
                    plane = axes[:, camera_axis] - normalized[dim] * axes[:, 1]
                    equation(
                        [(key, plane)],
                        -np.dot(point - origin, plane),
                        7 * max(camera[1], 0.05) / focal,
                    )
        for frame, slot, side, joint, partner, region in surfaces:
            axes = data["camera_axes"][frame]
            origin = data["camera_origin"][frame]
            focal = data["focal"][frame]
            point = body[frame, slot, joint]
            pixel = data["observed_px"][frame, slot, joint]
            if not np.isfinite(pixel).all() or not data["status"][frame, slot, joint]:
                continue
            weights = contact_site(
                body[frame, partner], region, pixel, axes, origin, focal, data["size"]
            )
            target_point = weights @ body[frame, partner]
            for axis in range(3):
                unit = np.eye(3)[axis]
                equation(
                    [((frame, slot, side), unit)],
                    target_point[axis] - point[axis],
                    0.02,
                )
        # Linearize the reachable annulus around each shoulder. The subsequent
        # exact IK must receive a reachable wrist target or it would silently
        # clip the target and undo an otherwise correct hand contact.
        for _ in range(5):
            matrix = sparse.coo_matrix(
                (vals, (rows, cols)), shape=(len(target), 3 * len(keys))
            ).tocsr()
            changes = lsqr(matrix, target, atol=1e-6, btol=1e-6)[0].reshape(-1, 3)
            added = 0
            for key, delta in zip(keys, changes):
                frame, slot, side = key
                shoulder, elbow, wrist = ((11, 12, 13), (14, 15, 16))[side]
                pose = body[frame, slot]
                upper = np.linalg.norm(pose[elbow] - pose[shoulder])
                lower = np.linalg.norm(pose[wrist] - pose[elbow])
                vec = pose[wrist] + delta - pose[shoulder]
                distance = np.linalg.norm(vec)
                near, far = abs(upper - lower) + 1e-6, upper + lower - 1e-6
                if distance > far or distance < near:
                    direction = vec / max(distance, 1e-9)
                    boundary = np.clip(distance, near, far)
                    desired = boundary - np.dot(pose[wrist] - pose[shoulder], direction)
                    equation([(key, direction)], desired, 0.002)
                    added += 1
            if not added:
                break
        original = body.copy()
        before_pixels, _ = project(data, original)
        arms = np.array([11, 12, 13, *A.PALMS[0], 14, 15, 16, *A.PALMS[1]])
        valid = (data["status"][lo:hi, :, arms] > 0) & np.isin(
            origins[lo:hi, :, arms], (1, 2)
        )
        measured = data["observed_px"][lo:hi, :, arms]
        valid &= np.isfinite(measured).all(axis=-1)
        baseline_error = np.linalg.norm(
            before_pixels[lo:hi, :, arms] - measured, axis=-1
        )
        baseline_accel = np.linalg.norm(
            np.diff(before[:, :, arms], n=2, axis=0), axis=-1
        )
        alpha = np.ones(hi - lo)

        def apply_changes():
            body[lo:hi] = before
            for slot, side in sorted(used):
                frames = [
                    f
                    for f in range(lo, hi)
                    if (f, slot, side) in index and alpha[f - lo] > 1e-8
                ]
                if not frames:
                    continue
                pose = body[frames, slot].copy()
                chain = ((11, 12, 13), (14, 15, 16))[side]
                delta = np.array(
                    [changes[index[(f, slot, side)]] * alpha[f - lo] for f in frames]
                )
                solve_limb(pose, chain, pose[:, chain[-1]] + delta, list(A.PALMS[side]))
                body[frames, slot] = pose

        for iteration in range(25):
            apply_changes()
            bad = np.zeros(hi - lo, dtype=bool)
            after_pixels, _ = project(data, body)
            error = np.linalg.norm(after_pixels[lo:hi, :, arms] - measured, axis=-1)
            bad |= np.any(valid & (error > baseline_error + 5.0), axis=(1, 2))
            if hi - lo >= 3:
                accel = np.linalg.norm(
                    np.diff(body[lo:hi, :, arms], n=2, axis=0), axis=-1
                )
                bad[1:-1] |= np.any(accel > baseline_accel + 0.005, axis=(1, 2))
            for frame, pair, _ in contacts:
                (slot1, _, joint1), (slot2, _, joint2) = pair
                old_gap = np.linalg.norm(
                    before[frame - lo, slot1, joint1]
                    - before[frame - lo, slot2, joint2]
                )
                new_gap = np.linalg.norm(
                    body[frame, slot1, joint1] - body[frame, slot2, joint2]
                )
                if old_gap <= 0.08 and new_gap > old_gap + 0.005:
                    bad[frame - lo] = True
            for frame, slot, _, joint, partner, region in surfaces:
                pixel = data["observed_px"][frame, slot, joint]
                if (
                    not np.isfinite(pixel).all()
                    or not data["status"][frame, slot, joint]
                ):
                    continue
                site = contact_site(
                    before[frame - lo, partner],
                    region,
                    pixel,
                    data["camera_axes"][frame],
                    data["camera_origin"][frame],
                    data["focal"][frame],
                    data["size"],
                )
                old_gap = np.linalg.norm(
                    before[frame - lo, slot, joint] - site @ before[frame - lo, partner]
                )
                new_gap = np.linalg.norm(
                    body[frame, slot, joint] - site @ body[frame, partner]
                )
                if old_gap <= 0.08 and new_gap > old_gap + 0.005:
                    bad[frame - lo] = True
            if not bad.any():
                break
            positions = np.arange(hi - lo)
            for point in np.flatnonzero(bad):
                distance = np.clip((abs(positions - point) - 2) / margin, 0.0, 1.0)
                alpha = np.minimum(alpha, 0.5 - 0.5 * np.cos(np.pi * distance))
        else:
            # Keep unresolved local corrections out of the delivered motion.
            alpha[:] = 0
            apply_changes()
            rejected.append(int(lo))
    projected, _ = project(data, body)
    return dict(
        data,
        xyz=body.astype(data["xyz"].dtype),
        projected_px=projected.astype("f4"),
        interaction_rejected_shots=np.asarray(rejected, dtype=np.int32),
    )
