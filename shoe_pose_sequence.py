"""Fit measured shoe orientation and its visible shin without relabelling legs."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import anatomy
from limb_fit import solve_limb
from screenfit import project
from shoe_association import _direct_landmark

CHAINS = ((4, 5, 6), (1, 2, 3))


def _pose(original, chain, foot, delta, angle):
    pose = original[None].copy()
    ankle = chain[-1]
    solve_limb(pose, chain, (pose[:, ankle] + delta), list(foot))
    center = pose[0, ankle].copy()
    rotation = Rotation.from_rotvec(
        np.asarray(angle) if np.ndim(angle) else [0, 0, angle]
    ).as_matrix()
    pose[0, list(foot)] = (pose[0, list(foot)] - center) @ rotation.T + center
    return pose[0]


def _project_frame(data, frame, pose):
    camera = (pose - data["camera_origin"][frame]) @ data["camera_axes"][frame]
    scale = data["focal"][frame] * data["size"][0]
    return (
        camera[:, [0, 2]] / np.maximum(camera[:, 1, None], 0.05) * [1, -1] * scale
        + data["size"] / 2
    )


def _bone_tip_target(data, frame, pose, foot, heel, outline_tip):
    """Compare a bare-foot rig with shoe outline direction at rig scale."""
    source_vector = outline_tip - heel
    source_length = np.linalg.norm(source_vector)
    if source_length < 1e-6:
        return outline_tip
    toe = (pose[foot[2]] + pose[foot[3]]) / 2
    length = np.linalg.norm(toe - pose[foot[0]])
    camera = (pose[foot[0]] - data["camera_origin"][frame]) @ data["camera_axes"][frame]
    projected_length = (
        length * data["focal"][frame] * data["size"][0] / max(camera[1], 0.05)
    )
    return heel + source_vector / source_length * min(source_length, projected_length)


def _relative_pitch_lift(heel, tip, baseline_angle, foot_length):
    vector = tip - heel
    image_angle = np.arctan2(vector[1], abs(vector[0]))
    return foot_length * np.sin(image_angle - baseline_angle)


def _measure(pixel, chain, foot, heel, tip, line):
    a, b = pixel[chain[1]], pixel[chain[2]]
    vector = b - a
    length = max(np.linalg.norm(vector), 1e-6)
    perpendicular = np.array([-vector[1], vector[0]]) / length
    return np.r_[
        (pixel[foot[0]] - heel) / 12,
        ((pixel[foot[2]] + pixel[foot[3]]) / 2 - tip) / 12,
        (line - a) @ perpendicular / 12,
    ]


def fit_shoe_pose_sequences(data, pages):
    """Use named shoe/shin evidence to choose a sequence of anatomical candidates.

    Side is a candidate, not a ground-truth label. The result records whether a
    source-backed assignment was available. Original joint indices are preserved.
    """
    body = data["xyz"].astype(float).copy()
    slots = {int(actor): i for i, actor in enumerate(data["actor_ids"])}
    lines = defaultdict(dict)
    shoes = defaultdict(lambda: defaultdict(dict))
    level_frames = defaultdict(set)
    segment = {}
    active = set()
    for frame, page in enumerate(pages):
        present = set(map(int, page.get("actors", {})))
        for actor in present:
            if page.get("cut") or actor not in active:
                segment[actor] = frame
        for entry in page.get("shoe_limb_centerlines", ()):
            xy = np.asarray(entry["xy"], dtype=float)
            if xy.shape == (2, 2) and np.isfinite(xy).all():
                if entry["actor"] in present:
                    lines[
                        (entry["actor"], str(entry["track"]), segment[entry["actor"]])
                    ][frame] = xy
        for item in page.get("shoe_tracks", ()):
            if item.get("feature") in ("heel", "tip"):
                xy = np.asarray(item["xy"], dtype=float)
                if xy.shape == (2,) and np.isfinite(xy).all():
                    if item["actor"] in present:
                        shoe_key = (
                            item["actor"],
                            str(item["track"]),
                            segment[item["actor"]],
                        )
                        shoes[shoe_key][item["feature"]][frame] = xy
                        if (
                            item.get("feature") == "heel"
                            and item.get("relative_height_to_tip") == "level"
                        ):
                            level_frames[shoe_key].add(frame)
        active = present
    state = np.zeros(body.shape[:2] + (2,), np.uint8)
    rejected = np.zeros(body.shape[:2] + (2,), np.uint8)
    line_counts = defaultdict(int)
    for (actor, _, _), recorded in lines.items():
        for frame in recorded:
            line_counts[actor, frame] += 1
    jobs = []
    for key, recorded in lines.items():
        frames = np.array(sorted(recorded))
        for group in np.split(frames, np.flatnonzero(np.diff(frames) != 1) + 1):
            if len(group):
                jobs.append(
                    (key, {int(frame): recorded[int(frame)] for frame in group})
                )
    for key, recorded in jobs:
        if key not in shoes or key[0] not in slots:
            continue
        features = shoes[key]
        if not features["heel"] or not features["tip"]:
            continue
        baseline_angles = []
        for anchor in level_frames[key]:
            if anchor in features["heel"] and anchor in features["tip"]:
                vector = features["tip"][anchor] - features["heel"][anchor]
                baseline_angles.append((anchor, np.arctan2(vector[1], abs(vector[0]))))
        observations = []
        for frame, line in sorted(recorded.items()):
            values = []
            for feature in ("heel", "tip"):
                anchors = features[feature]
                nearest = sorted(anchors, key=lambda x: abs(x - frame))
                if not nearest or abs(nearest[0] - frame) > float(data["fps"]) * 0.25:
                    break
                lo = max((x for x in anchors if x <= frame), default=nearest[0])
                hi = min((x for x in anchors if x >= frame), default=nearest[0])
                if lo != hi and hi - lo <= float(data["fps"]) * 0.5:
                    weight = (frame - lo) / (hi - lo)
                    values.append((1 - weight) * anchors[lo] + weight * anchors[hi])
                else:
                    values.append(anchors[nearest[0]])
            if len(values) == 2:
                observations.append((frame, *values, line))
        if not observations or any(
            line_counts[key[0], frame] > 1 for frame, *_ in observations
        ):
            continue
        slot = slots[key[0]]
        candidates = []
        for side, chain in enumerate(CHAINS):
            foot = anatomy.FEET[side]
            fitted = []
            cost = 0.0
            for frame, heel, tip, line in observations:
                original = body[frame, slot]
                if not np.isfinite(original[list(chain) + list(foot)]).all():
                    fitted = []
                    break
                bone_tip = _bone_tip_target(data, frame, original, foot, heel, tip)
                excluded = set(
                    pages[frame].get("untrusted_landmarks", {}).get(str(key[0]), ())
                )
                marks = [
                    (joint, mark)
                    for observed_chain in CHAINS
                    for joint in observed_chain
                    if joint not in excluded
                    and (mark := _direct_landmark(pages[frame], key[0], joint))
                    is not None
                ]

                def residual(parameters):
                    pose = _pose(original, chain, foot, parameters[:3], parameters[3:])
                    image = _project_frame(data, frame, pose)
                    landmark_residual = (
                        np.concatenate(
                            [(image[joint] - mark) / 20.0 for joint, mark in marks]
                        )
                        if marks
                        else np.empty(0)
                    )
                    # Preserve the previous support-height estimate softly;
                    # 2D shoe outlines alone do not establish metric height.
                    support_change = (
                        np.min(pose[list(foot), 2]) - np.min(original[list(foot), 2])
                    ) / 0.04
                    pitch_residual = 0.0
                    if baseline_angles:
                        _, base_angle = min(
                            baseline_angles, key=lambda pair: abs(pair[0] - frame)
                        )
                        foot_length = np.linalg.norm(
                            original[foot[0]]
                            - (original[foot[2]] + original[foot[3]]) / 2
                        )
                        desired_lift = _relative_pitch_lift(
                            heel, tip, base_angle, foot_length
                        )
                        actual_lift = (
                            pose[foot[0], 2] - (pose[foot[2], 2] + pose[foot[3], 2]) / 2
                        )
                        pitch_residual = (actual_lift - desired_lift) / 0.008
                    return np.r_[
                        _measure(image, chain, foot, heel, bone_tip, line),
                        landmark_residual,
                        support_change,
                        pitch_residual,
                        parameters[:3] / 0.3,
                        parameters[3:] / 2.0,
                        np.minimum(pose[list(foot), 2], 0.0) / 0.003,
                    ]

                solution = least_squares(
                    residual,
                    np.zeros(6),
                    max_nfev=100,
                    bounds=(
                        [-0.6, -0.6, -0.6, -np.pi, -np.pi, -np.pi],
                        [0.6, 0.6, 0.6, np.pi, np.pi, np.pi],
                    ),
                )
                fitted.append(solution.x)
                cost += np.sum(residual(solution.x) ** 2)
            candidates.append((cost if fitted else np.inf, fitted))
        side = int(np.argmin([c[0] for c in candidates]))
        if not np.isfinite(candidates[side][0]):
            continue
        frames = np.array([x[0] for x in observations])
        if len(frames) < 3 or np.any(np.diff(frames) != 1):
            continue
        parameters = gaussian_filter1d(
            np.asarray(candidates[side][1]), 1.0, axis=0, mode="nearest"
        )
        chain, foot = CHAINS[side], anatomy.FEET[side]
        # Test each frame against its own direct landmarks; a local conflict
        # should not discard evidence from every other frame in the shot.
        weights = []
        for (frame, heel, tip, line), values in zip(observations, parameters):
            original = body[frame, slot]
            before = _project_frame(data, frame, original)
            bone_tip = _bone_tip_target(data, frame, original, foot, heel, tip)

            def errors(pixel):
                return np.array(
                    [
                        np.linalg.norm(pixel[foot[0]] - heel),
                        np.linalg.norm(
                            (pixel[foot[2]] + pixel[foot[3]]) / 2 - bone_tip
                        ),
                    ]
                )

            selected = 0.0
            for weight in (1.0, 0.75, 0.5, 0.25, 0.125):
                trial = values * weight
                after = _project_frame(
                    data, frame, _pose(original, chain, foot, trial[:3], trial[3:])
                )
                good = not np.any(errors(after) > errors(before) + 12.0)
                for joint in chain:
                    mark = (
                        None
                        if joint
                        in pages[frame]
                        .get("untrusted_landmarks", {})
                        .get(str(key[0]), ())
                        else _direct_landmark(pages[frame], key[0], joint)
                    )
                    if (
                        mark is not None
                        and np.linalg.norm(after[joint] - mark)
                        > np.linalg.norm(before[joint] - mark) + 12.0
                    ):
                        good = False
                if good:
                    selected = weight
                    break
            weights.append(selected)
        # Smooth only downward from the locally safe weight.
        weights = np.asarray(weights)
        weights = np.minimum(
            weights,
            gaussian_filter1d(
                minimum_filter1d(weights, size=3, mode="nearest"), 1.0, mode="nearest"
            ),
        )
        parameters *= weights[:, None]
        if not np.any(weights):
            rejected[frames, slot, side] = 1
            continue
        cuts = np.r_[data["cuts"], len(body)]
        shot_start = max(c for c in cuts if c <= frames[0])
        shot_end = min(c for c in cuts if c > frames[-1])
        margin = max(1, round(float(data["fps"]) * 0.75))
        begin, end = (
            max(shot_start, frames[0] - margin),
            min(shot_end, frames[-1] + margin + 1),
        )
        while begin < frames[0] and any(
            str(key[0]) not in page.get("actors", {})
            for page in pages[begin : frames[0]]
        ):
            begin += 1
        while end > frames[-1] + 1 and any(
            str(key[0]) not in page.get("actors", {})
            for page in pages[frames[-1] + 1 : end]
        ):
            end -= 1
        for frame in range(begin, end):
            before = body[frame, slot]
            if not np.isfinite(before[list(chain) + list(foot)]).all():
                continue
            distance = max(frames[0] - frame, frame - frames[-1], 0)
            weight = max(0.0, 1.0 - distance / margin)
            weight = weight * weight * (3.0 - 2.0 * weight)
            values = (
                np.array(
                    [np.interp(frame, frames, parameters[:, axis]) for axis in range(6)]
                )
                * weight
            )
            body[frame, slot] = _pose(before, chain, foot, values[:3], values[3:])
            state[frame, slot, side] = 1
        interval = body[begin:end, slot].copy()
        if np.isfinite(interval[:, list(chain) + list(foot)]).all():
            ankle = gaussian_filter1d(
                interval[:, chain[-1]], 1.5, axis=0, mode="nearest"
            )
            knee = gaussian_filter1d(interval[:, chain[1]], 1.5, axis=0, mode="nearest")
            distance = np.minimum(np.arange(end - begin), np.arange(end - begin)[::-1])
            blend = np.clip(distance / max(1, margin // 2), 0.0, 1.0)[:, None]
            ankle = interval[:, chain[-1]] + blend * (ankle - interval[:, chain[-1]])
            knee = interval[:, chain[1]] + blend * (knee - interval[:, chain[1]])
            solve_limb(interval, chain, ankle, list(foot), bend=knee)
            forward = interval[:, foot[1]] - interval[:, foot[0]]
            angles = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
            target_angles = gaussian_filter1d(angles, 1.5, mode="nearest")
            for index in range(len(interval)):
                angle = (target_angles[index] - angles[index]) * blend[index, 0]
                cosine, sine = np.cos(angle), np.sin(angle)
                rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
                center = interval[index, chain[-1]].copy()
                interval[index, list(foot)] = (
                    interval[index, list(foot)] - center
                ) @ rotation.T + center
            original_floor = np.minimum(
                0.0, np.min(data["xyz"][begin:end, slot][:, list(foot), 2], axis=1)
            )
            for _ in range(3):
                below = original_floor - np.min(interval[:, list(foot), 2], axis=1)
                correction = np.maximum(0.0, below)
                if not np.any(correction > 1e-6):
                    break
                target = interval[:, chain[-1]].copy()
                target[:, 2] += correction
                solve_limb(interval, chain, target, list(foot))
            body[begin:end, slot] = interval
    projected, _ = project(data, body)
    return dict(
        data,
        xyz=body.astype("f4"),
        projected_px=projected.astype("f4"),
        shoe_pose_inferred=state,
        shoe_pose_rejected=rejected,
    )
