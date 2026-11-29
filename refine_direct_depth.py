"""Refit digitized poses to smooth their uncertain camera depth across adjacent frames."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

import anatomy
from stage_camera import observed_floor
from limb_fit import solve_limb
from airborne_trajectory import fit_airborne_legs
from knee_trajectory import solve_bend_path
from direct_frame_pose import (
    PARAMETERS,
    VISIBLE_ERROR_PX,
    CONTOUR_ERROR_PX,
    articulate,
    contact_site,
    fit_together,
    minimize,
    nearest_contact_patch,
    occluded_paths,
    pose_objective,
    pelvis_frame,
    facing_basis,
    rib_frame,
)

DEPTH_WEIGHT = 65.0
DEPTH_TIMESCALE = 0.09


def depth_targets(points, weights, fps):
    """Penalize acceleration across a continuous shot, retaining ground/contact anchors."""
    count = len(points)
    if count < 3:
        return points.copy()
    acceleration = diags(
        [1.0, -2.0, 1.0], [0, 1, 2], shape=(count - 2, count), format="csc"
    )
    # Second differences scale with the square of the sampling interval.
    # Express the smoothing timescale (90 ms) independently of frame rate.
    penalty = (fps * DEPTH_TIMESCALE) ** 4 * (acceleration.T @ acceleration)
    targets = np.empty_like(points)
    for joint in range(points.shape[1]):
        weight = weights[:, joint]
        targets[:, joint] = spsolve(
            penalty + diags(weight, format="csc"), points[:, joint] * weight[:, None]
        )
    return targets


def stance_prediction(previous, earlier, contacts, last_contacts, earlier_contacts, fps):
    """A continuing stance carries knee depth through single-view ambiguities."""
    joints, predicted = [], []
    if previous is not None:
        for chain, shoe in zip(((4, 5, 6), (1, 2, 3)), anatomy.FEET):
            if not set(shoe).intersection(contacts) or not set(shoe).intersection(last_contacts):
                continue
            target = previous[list(chain)].copy()
            if earlier is not None and set(shoe).intersection(earlier_contacts):
                decay = np.exp(-1 / (fps * DEPTH_TIMESCALE))
                target += decay * (target - earlier[list(chain)])
            predicted.extend(target)
            joints.extend(chain)
    return joints, np.asarray(predicted), DEPTH_WEIGHT * (fps * DEPTH_TIMESCALE) ** 2


def observed_motion_target(xy, status, previous_xy, previous_status, previous_projection, fps):
    """Carry the measured image displacement, letting a previous fitting error decay."""
    joints = np.flatnonzero((status > 0) & (previous_status > 0))
    decay = np.exp(-1 / (fps * DEPTH_TIMESCALE))
    offset = previous_projection[joints] - previous_xy[joints]
    target = xy[joints] + decay * offset
    sigma = np.where((status[joints] == 1) & (previous_status[joints] == 1),
                     VISIBLE_ERROR_PX, CONTOUR_ERROR_PX)
    return joints, target, sigma


def torso_motion_targets(xy, status, previous_xy, previous_status, previous_projection):
    """Transport uncertain pelvis landmarks with the visible part of the same torso."""
    landmarks = np.array([0, 1, 4, 7, 8, 9, 11, 14, anatomy.WAIST, anatomy.STERNUM])
    both = (status[landmarks] > 0) & (previous_status[landmarks] > 0)
    marks = landmarks[both]
    ids, targets, sigmas = [], [], []
    for joint in (0, 1, 4):
        others = marks[marks != joint]
        if status[joint] == 1 or len(others) < 3:
            continue
        old = previous_xy[others, 0] + 1j * previous_xy[others, 1]
        new = xy[others, 0] + 1j * xy[others, 1]
        variance = np.where((status[others] == 1) & (previous_status[others] == 1),
                            VISIBLE_ERROR_PX**2, CONTOUR_ERROR_PX**2)
        w = 1 / variance
        center, dest = (np.average(v, weights=w) for v in (old, new))
        offsets = old - center
        spread = np.average(abs(offsets)**2, weights=w)
        if spread < np.average(variance, weights=w):
            continue
        rotation_scale = np.average(offsets.conj() * (new-dest), weights=w) / spread
        location = complex(*previous_projection[joint])
        target = dest + rotation_scale * (location-center)
        fit_error = np.average(abs(dest + rotation_scale*offsets - new)**2, weights=w)
        leverage = 1 + abs(location-center)**2 / spread
        uncertainty = VISIBLE_ERROR_PX**2 + leverage * (fit_error + 1/w.sum())
        if status[joint] and previous_status[joint]:
            # An independently moving hip can disagree with the chest during a twist.
            measured = complex(*(xy[joint]-previous_xy[joint]))
            uncertainty += abs(target-location-measured)**2
        ids.append(joint)
        targets.append([target.real, target.imag])
        sigmas.append(np.sqrt(uncertainty))
    return np.array(ids, int), np.asarray(targets).reshape(-1, 2), np.asarray(sigmas)


def upper_depth_prediction(prior, earlier, fps, headings=None):
    """Predict stage-relative and turning-body motion separately during a spin."""
    if prior is None:
        return None
    ids = [8, 9, 10, 11, 14, 12, 15, 13, 16]
    relative = prior[ids] - prior[0]
    fixed = relative.copy()
    before = None if earlier is None else earlier[ids] - earlier[0]
    precision = DEPTH_WEIGHT * (fps * DEPTH_TIMESCALE) ** 2
    decay = np.exp(-1 / (fps * DEPTH_TIMESCALE))
    if before is not None:
        fixed += decay * (relative - before)
    if headings is None:
        return ids, fixed, precision

    current_heading, prior_heading, earlier_heading = headings
    if before is not None:
        if earlier_heading is not None:
            before = before @ earlier_heading @ prior_heading.T
        relative += decay * (relative - before)
    turning = relative @ prior_heading @ current_heading.T

    # Torso landmarks follow the observed heading. An arm can follow the torso
    # or move independently, for instance when the hand holds a partner.
    # Use the mean and spread of the two predicted positions for the arms.
    arms = np.isin(ids, [12, 15, 13, 16])
    difference = (turning - fixed) * .5
    turning[arms] -= difference[arms]
    sigma = np.where(arms, np.linalg.norm(difference, axis=1), 0.)
    return ids, turning, 1 / np.hypot(1 / precision, sigma)


def arm_depth_precision(prediction, base, xy, status, axes, origin, focal, size):
    """Weaken an extrapolation when observed foreshortening requires a different depth."""
    if prediction is None:
        return None
    ids, relative, precision = prediction
    weights = np.broadcast_to(precision, (len(ids),)).astype(float, copy=True)
    for parent, child in ((11, 12), (12, 13), (14, 15), (15, 16)):
        marks = status[[parent, child]]
        if not marks.all():
            continue
        uv = (xy[[parent, child]] - size / 2) / (focal * size[0])
        local = np.column_stack((uv[:, 0], np.ones(2), -uv[:, 1]))
        depth = (base[parent] - origin) @ axes[:, 1]
        if depth <= 0:
            continue
        anchor = local[0] * depth
        ray = local[1] / np.linalg.norm(local[1])
        transverse = np.linalg.norm(anchor - (anchor @ ray) * ray)
        sigma = np.linalg.norm(np.where(marks == 1, VISIBLE_ERROR_PX, CONTOUR_ERROR_PX))
        noise = sigma * depth / (focal * size[0])
        length = np.linalg.norm(base[child] - base[parent])
        # The two intersections of a sphere with the viewing ray permit either
        # depth sign. Digitization error makes each intersection an interval.
        distances = np.maximum(0., transverse + np.array([noise, -noise]))
        lo, hi = np.sqrt(np.maximum(0., length**2 - distances**2))
        difference = relative[ids.index(child)] - relative[ids.index(parent)]
        predicted = abs(difference @ (axes @ ray))
        miss = max(lo - predicted, predicted - hi, 0.)
        weights[ids.index(child)] *= noise / np.hypot(noise, miss)
    return ids, relative, weights


def reappearing_paths(pages, data, paths):
    """Back-project a newly seen joint's local motion into its immediately preceding occlusion."""
    cuts = set(data["cuts"])
    fps = float(data["fps"])
    for a, who in enumerate(map(str, data["actor_ids"])):
        future = {}
        for i in reversed(range(len(pages))):
            if i + 1 in cuts or (i + 1 < len(pages) and
                    (data["span"][i, a] != data["span"][i+1, a]
                     or pages[i + 1]["frame"] != pages[i]["frame"] + 1)):
                future.clear()
            root, neck = data["projected_px"][i, a, [0, 9]]
            center = complex(*root)
            spine = complex(*(neck-root))
            if not np.isfinite(spine) or abs(spine) <= CONTOUR_ERROR_PX or data["span"][i, a] < 0:
                future.clear()
                continue
            row = pages[i]
            hidden = {j for r in row.get("occlusions", {}).get(who, ()) if "beyond_edge" not in r
                      for j in r["joints"]}
            marks = row["actors"].get(who, {})
            paired = {item[0] for item in paths[i].get(who, ())}
            for j in list(future):
                if str(j) in marks:
                    continue
                if j not in hidden:
                    del future[j]
                    continue
                if j in paired:
                    continue
                at, location, velocity, sigma = future[j]
                steps = at - i
                # Velocity farther back is unknown; its influence saturates with time.
                travel = -np.expm1(-steps / (fps * DEPTH_TIMESCALE)) / -np.expm1(-1 / (fps * DEPTH_TIMESCALE))
                target = center + (location - travel * velocity) * spine
                uncertainty = np.hypot(sigma, steps * CONTOUR_ERROR_PX)
                paths[i].setdefault(who, []).append((j, [target.real, target.imag], uncertainty))
            for name, (x, y, status) in marks.items():
                j = int(name)
                pos = (complex(x, y) - center) / spine
                nxt = future.get(j)
                velocity = nxt[1] - pos if nxt is not None and nxt[0] == i+1 else 0j
                sigma = VISIBLE_ERROR_PX if status == "visible" else CONTOUR_ERROR_PX
                future[j] = i, pos, velocity, sigma
    return paths


def depth_objective(base, pose_args, rays, targets, hidden_joints=(), stance=None, motion=None,
                    upper_motion=None, pelvis_motion=None):
    fit, project = pose_objective(base, *pose_args)
    if stance is not None and stance[0]:
        joints, predicted, weight = stance
        difference = base[joints] - targets[joints]
        longitudinal = np.sum(difference * rays[joints], axis=-1)
        transverse = difference - longitudinal[:, None] * rays[joints]
        # Strengthen the stance prior only when the first-fit depth disagrees
        # with its temporal path more than the visible transverse motion does.
        variance = np.sum(transverse**2, axis=-1) + anatomy.JOINT_RADIUS**2
        weight = weight * longitudinal**2 / (longitudinal**2 + variance)

    def evaluate(params, poses):
        # Preserve image-plane motion. Only penalize the displacement along
        # each joint's viewing ray, where one camera supplies no triangulation.
        along_ray = np.sum((poses - targets) * rays, axis=-1)
        residuals = [fit(params, poses), along_ray * DEPTH_WEIGHT]
        if pelvis_motion is not None:
            target, precision = pelvis_motion
            residuals.append((poses[:, 0] - target) * precision)
        if upper_motion is not None:
            ids, relative_target, depth_precision = upper_motion
            change = poses[:, ids] - poses[:, :1] - relative_target
            residuals.append(np.sum(change * rays[ids], axis=-1) * depth_precision)
        if motion is not None and len(motion[0]):
            measured, target, sigma = motion
            error = (project(poses[:, measured]) - target) / sigma[:, None]
            residuals.append(error.reshape(len(poses), -1))
        if stance is not None and stance[0]:
            error = np.sum((poses[:, joints] - predicted) * rays[joints], axis=-1)
            residuals.append(error * weight)
        if len(hidden_joints):
            # No pixel locates these joints inside the occluder. Extend the
            # temporal path in the image plane too, while retaining its mask.
            delta = poses[:, hidden_joints] - targets[hidden_joints]
            across = delta - along_ray[:, hidden_joints, None] * rays[hidden_joints]
            residuals.append(across.reshape(len(poses), -1) * DEPTH_WEIGHT)
        return np.concatenate(residuals, axis=1)

    return evaluate, project


def fit_knee_trajectories(pages, data, first=0):
    """Resolve depth flips with the hip, ankle, foot contacts and upper body fixed."""
    return fit_bend_trajectories(pages, data, ((1, 2, 3), (4, 5, 6)), first)


def fit_elbow_trajectories(pages, data, first=0):
    """Fit the two elbows while keeping shoulders, wrists, hands and their contacts fixed."""
    return fit_bend_trajectories(pages, data, ((11, 12, 13), (14, 15, 16)), first)


def fit_bend_trajectories(pages, data, chains, first):
    xyz = data["xyz"].copy()
    projected = data["projected_px"].copy()
    boundaries = sorted({0, len(xyz), *map(int, data["cuts"])})
    for slot in range(len(data["actor_ids"])):
        for start, stop in zip(boundaries, boundaries[1:]):
            if stop <= first:
                continue
            active = data["span"][start:stop, slot] >= 0
            edges = np.flatnonzero(np.diff(np.r_[False, active, False])) + start
            for lo, hi in edges.reshape(-1, 2):
                if hi <= first:
                    continue
                lo = max(lo, first - 1)
                frames = slice(lo, hi)
                pose = xyz[frames, slot]
                joints = pose[:, [c[1] for c in chains]].astype(float)
                reference = depth_targets(joints, np.ones(joints.shape[:2]), float(data["fps"]))
                keep = int(lo < first)
                for limb, chain in enumerate(chains):
                    points, pixels = solve_bend_path(
                        pose, chain, data, frames, slot, pages[frames],
                        reference[:, limb], DEPTH_TIMESCALE, bool(keep),
                    )
                    joint = chain[1]
                    xyz[lo+keep:hi, slot, joint] = points[keep:]
                    projected[lo+keep:hi, slot, joint] = pixels[keep:]
    return dict(data, xyz=xyz, projected_px=projected)


def carry_contact_pixel(data, start, frame, src, joint, dst):
    """Move an observed pixel with neighbouring anatomical landmarks visible in both images."""
    wrist = anatomy.PARENT[joint]
    references = [(src, wrist), (src, anatomy.PARENT[wrist])]
    references.extend((dst, k) for k in (0, 7, 8, 9, 11, 14, anatomy.WAIST, anatomy.STERNUM))
    points, moved, precision = [], [], []
    for a, k in references:
        states = data["status"][[start, frame], a, k]
        if states.all():
            xy = data["observed_px"][[start, frame], a, k]
            points.append(complex(*xy[0]))
            moved.append(complex(*xy[1]))
            precision.append(1. if min(states) == 1 else .35)
    if not points:
        return None
    xy = complex(*data["observed_px"][start, src, joint])
    points, moved = np.array(points), np.array(moved)
    weights = np.array(precision) / np.maximum(abs(points - xy), 5.)**2
    center, target = (np.average(v, weights=weights) for v in (points, moved))
    offsets = points - center
    variance = np.sum(weights * abs(offsets)**2)
    scale = np.sum(weights * offsets.conjugate() * (moved-target)) / variance if variance > 1e-8 else 1.
    prediction = target + scale * (xy-center)
    return np.array([prediction.real, prediction.imag])


def anchor_hidden_contacts(pages, data):
    """Transport actual contact endpoints through explicitly marked, unbroken holds."""
    actors = data["actor_ids"].tolist()
    cuts = set(map(int, data["cuts"]))
    links = [[dict(link) for link in page.get("links", [])] for page in pages]
    observed, missing = {}, {}
    for i, entries in enumerate(links):
        for link in entries:
            if "surface" in link:
                (a, j), (b, region) = link["surface"]
                observed[i, a, j, b] = region
            elif "inferred_surface" in link:
                (a, j), (b, regions) = link["inferred_surface"]
                missing.setdefault((a, j, b), {})[i] = (link, regions)
    for key, gap in missing.items():
        a, j, b = key
        src, dst = actors.index(a), actors.index(b)
        indices = sorted(gap)
        breaks = [k for k in range(1, len(indices))
                  if indices[k] != indices[k-1] + 1 or indices[k] in cuts]
        for segment in np.split(indices, breaks):
            lo, hi = int(segment[0]), int(segment[-1])
            anchors = []
            for i, crossing in ((lo-1, lo), (hi+1, hi+1)):
                region = observed.get((i, *key))
                if region is None or crossing in cuts or not data["status"][i, src, j]:
                    continue
                site = contact_site(data["xyz"][i, dst], region, data["observed_px"][i, src, j],
                                    data["camera_axes"][i], data["camera_origin"][i],
                                    data["focal"][i], data["size"])
                anchors.append((i, site @ anatomy.REST))
            if not anchors:
                continue
            for i in segment:
                link, regions = gap[i]
                start, start_point = anchors[0]
                end, end_point = anchors[-1]
                mix = (i-start) / (end-start) if end != start else 0.
                point = start_point + mix * (end_point - start_point)
                link["body_site"] = nearest_contact_patch(anatomy.REST, point, regions)
                if start == end:
                    # A single sighting identifies a patch, but its location
                    # on the garment gets less certain while the hand is hidden.
                    elapsed = abs(i-start) / float(data["fps"])
                    link["site_confidence"] = 1 / np.hypot(1., elapsed / DEPTH_TIMESCALE)
                if start != end:
                    forward = carry_contact_pixel(data, start, i, src, j, dst)
                    backward = carry_contact_pixel(data, end, i, src, j, dst)
                    if forward is not None and backward is not None:
                        target = (1-mix) * forward + mix * backward
                        # Two independently transported observations can disagree
                        # under rotation. Let this disagreement weaken the image cue.
                        sigma = np.sqrt(5.**2 + mix * (1-mix) * np.sum((forward-backward)**2))
                        link["contact_pixel"] = (target, sigma)
    return links


def pelvis_starts(base, prior):
    """Keep the observed upper body and ankles when testing ambiguous hip headings."""
    rib = rib_frame(base)
    goals = np.stack([rib, rib @ rib_frame(prior).T @ pelvis_frame(prior)])
    turns = goals @ pelvis_frame(base).T
    starts = np.repeat(base[None], len(goals), axis=0)
    joints = [0, 1, 4, anatomy.PELVIS]
    waist = base[anatomy.WAIST]
    starts[:, joints] = (base[joints] - waist) @ turns.transpose(0, 2, 1) + waist
    for (hip, knee, ankle), foot in zip(((4, 5, 6), (1, 2, 3)), anatomy.FEET):
        leg = [knee, ankle, *foot]
        starts[:, leg] += (starts[:, hip] - base[hip])[:, None]
        solve_limb(starts, (hip, knee, ankle), np.broadcast_to(base[ankle], (len(goals), 3)),
                   list(foot), bend=base[knee])
    return np.concatenate([base[None], starts])


def bridge_floor_support(pages, data):
    """Infer short gaps between observations of the same supporting surface."""
    result = list(pages)
    cuts = set(data["cuts"])
    fps = float(data["fps"])
    for actor, who in enumerate(map(str, data["actor_ids"])):
        last = {}
        for i, row in enumerate(pages):
            if (i in cuts or data["span"][i, actor] < 0
                    or (i and data["span"][i, actor] != data["span"][i-1, actor])
                    or (i and row["frame"] != pages[i-1]["frame"] + 1)):
                last.clear()
            if data["span"][i, actor] < 0:
                continue
            for entry in row.get("floor_surfaces", {}).get(who, ()):
                j = entry["joint"]
                start = last.pop(j, None)
                if entry["state"] != "contact":
                    continue
                last[j] = i
                if start is None or not 0 < (i-start-1)/fps <= DEPTH_TIMESCALE:
                    continue
                # Visible vertical excursions contradict continued contact even
                # when both endpoints were on the floor.
                observations = data["observed_px"][start:i+1, actor, j, 1]
                known = np.isfinite(observations)
                if known[0] and known[-1]:
                    linear = np.linspace(observations[0], observations[-1], len(observations))
                    if np.any(abs(observations[known] - linear[known]) > CONTOUR_ERROR_PX):
                        continue
                strength = np.exp(-(i-start-1) / (fps*DEPTH_TIMESCALE))
                for k in range(start+1, i):
                    floor = dict(result[k].get("floor_surfaces", {}))
                    floor[who] = [*floor.get(who, ()), {"joint": j, "state": "inferred",
                                                        "strength": float(strength)}]
                    result[k] = dict(result[k], floor_surfaces=floor)
    return result


def refine(notes, data, from_frame=None):
    pages = notes["pages"]
    actors = data["actor_ids"].tolist()
    frames = data["source_frame"]
    if [row["frame"] for row in pages] != frames.tolist() or str(
        data["source"]
    ) != notes["source"]:
        raise ValueError("판독 자료의 원본과 프레임이 일치해야 합니다.")
    if from_frame is not None and from_frame not in frames:
        raise ValueError("시작 프레임이 자세 파일에 없습니다.")
    first = 0 if from_frame is None else int(np.searchsorted(frames, from_frame))
    pages = bridge_floor_support(pages, data)
    seed = data["xyz"].astype(float)
    status = data["status"]
    active = data["span"] >= 0
    weights = np.where(status == 0, 0.6, 1.0)
    covered = np.zeros_like(status, dtype=bool)
    cuts = set(map(int, data["cuts"]))
    # Resection aligns the two views to the same stage when the annotated
    # action continues. World-space trajectories then cross the edit, while
    # optical flow, image offsets and silhouettes still stop at every cut.
    world_cuts = {i for i in cuts if i >= len(pages) or not pages[i].get("continuous_action")}
    boundaries = sorted(world_cuts | {0, len(frames)})
    for i, row in enumerate(pages):
        for who, regions in row.get("occlusions", {}).items():
            a = actors.index(int(who))
            for region in regions:
                ids = np.asarray(region["joints"], dtype=int)
                missing = ids[status[i, a, ids] == 0]
                covered[i, a, missing] = True
                weights[i, a, missing] = 0.01
        for who, contacts in row.get("floor_contacts", {}).items():
            a = actors.index(int(who))
            for ankle, foot in zip((6, 3), anatomy.FEET):
                grounded = set(foot).intersection(contacts)
                if grounded:
                    weights[i, a, list(grounded)] = 30.0
                if len(grounded) >= 2:
                    weights[i, a, [ankle, *foot]] = 30.0
        for who, supports in row.get("floor_surfaces", {}).items():
            for entry in supports:
                if entry["state"] == "contact":
                    weights[i, actors.index(int(who)), entry["joint"]] = 30.0
        for link in row.get("links", []):
            ends = (
                link.get("hands", [])
                or link.get("surface", [])[:1]
                or link.get("limb_contact", [])[:1]
            )
            for who, joint in ends:
                weights[i, actors.index(who), joint] = 8.0
    anchored_links = anchor_hidden_contacts(pages, data)
    targets = seed.copy()
    for start, end in zip(boundaries, boundaries[1:]):
        if end <= first:
            continue
        for actor in range(len(actors)):
            edges = np.flatnonzero(
                np.diff(np.r_[False, active[start:end, actor], False])
            )
            for lo, hi in edges.reshape(-1, 2) + start:
                if hi > first:
                    targets[lo:hi, actor] = depth_targets(
                        seed[lo:hi, actor], weights[lo:hi, actor], float(data["fps"])
                    )
    # A partner can hide the pelvis and the hand together. The first fit
    # supplies the missing local frame, while both hand endpoints still
    # have to come from visible source marks.
    spines = {str(who): data["projected_px"][:, a, [0, 9]]
              for a, who in enumerate(actors)}
    hidden = occluded_paths(pages, {int(frames[i]) for i in cuts}, spines)
    hidden = reappearing_paths(pages, data, hidden)
    final = seed.copy()
    projected = data["projected_px"].copy()
    for i in range(first, len(frames)):
        row = pages[i]
        axes, origin, focal = (
            data[k][i] for k in ("camera_axes", "camera_origin", "focal")
        )
        size = data["size"]
        bases, objectives = {}, {}
        for actor in np.flatnonzero(active[i]):
            who = str(actors[actor])
            base = seed[i, actor]
            prior = (
                final[i - 1, actor]
                if i and i not in world_cuts and active[i - 1, actor]
                and data["span"][i - 1, actor] == data["span"][i, actor]
                else None
            )
            earlier = (final[i - 2, actor] if prior is not None and i >= 2
                       and i - 1 not in world_cuts and active[i - 2, actor]
                       and data["span"][i - 2, actor] == data["span"][i, actor] else None)
            motion = None
            torso_has_motion = False
            if prior is not None and i not in cuts:
                observed = (data["observed_px"][i, actor], status[i, actor],
                            data["observed_px"][i-1, actor], status[i-1, actor], projected[i-1, actor])
                motion = observed_motion_target(*observed, float(data["fps"]))
                torso = torso_motion_targets(*observed)
                torso_has_motion = 0 in torso[0]
                if len(torso[0]) and motion is not None:
                    motion = tuple(np.concatenate(pair) for pair in zip(motion, torso))
            contacts = row.get("floor_contacts", {}).get(who, [])
            stance = stance_prediction(
                prior, earlier, contacts,
                pages[i - 1].get("floor_contacts", {}).get(who, []) if prior is not None else [],
                pages[i - 2].get("floor_contacts", {}).get(who, []) if earlier is not None else [],
                float(data["fps"]),
            )
            args = (
                axes,
                origin,
                focal,
                size,
                data["observed_px"][i, actor],
                status[i, actor],
                prior,
                row.get("shoulder_slope", {}).get(who),
                contacts,
                row.get("occlusions", {}).get(who, []),
                hidden[i].get(who, []),
                row.get("facing", {}).get(who),
                row.get("landmark_bounds", {}).get(who, []),
                row.get("floor_surfaces", {}).get(who, []),
                row.get("limb_contours", {}).get(who, []),
                row.get("limb_centerlines", {}).get(who, []),
                row.get("ear_axis", {}).get(who),
                observed_floor(row),
                row.get("seated_support", {}).get(who),
                row.get("toe_outlines", {}).get(who, []),
                row.get("torso_upright", {}).get(who, False),
            )
            rays = base - origin
            rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-9)
            aim = targets[i, actor]
            covered_ids = np.flatnonzero(covered[i, actor])
            headings = None
            if prior is not None:
                directions = [pages[k].get("facing", {}).get(who) if k >= 0 else None
                              for k in (i, i-1, i-2)]
                if directions[0] is not None and directions[1] is not None:
                    headings = [facing_basis(data["camera_axes"][i-offset], facing)
                                if facing is not None else None
                                for offset, facing in enumerate(directions)]
            upper_motion = upper_depth_prediction(prior, earlier, float(data["fps"]), headings)
            upper_motion = arm_depth_precision(upper_motion, base, data["observed_px"][i, actor],
                                               status[i, actor], axes, origin, focal, size)
            # An occlusion can change which garment edge bounds the hips in a
            # single image. Carry measured stage velocity through that change.
            # An independently visible pelvis still follows its image directly.
            pelvis_motion = None
            if earlier is not None and status[i, actor, 0] != 1 and not torso_has_motion:
                frame_scale = float(data["fps"]) * DEPTH_TIMESCALE
                velocity = (prior[0] - earlier[0]) * np.exp(-1. / frame_scale)
                pelvis_motion = (prior[0] + velocity, DEPTH_WEIGHT * frame_scale**2)
            evaluate, pixels = depth_objective(base, args, rays, aim, covered_ids, stance, motion,
                                               upper_motion, pelvis_motion)
            if (prior is not None and data["span"][i-1, actor] == data["span"][i, actor]
                    and np.any(status[i, actor, [1, 4]] != 1)):
                starts = pelvis_starts(base, prior)
                errors = evaluate(np.zeros((len(starts), PARAMETERS)), starts)
                base = starts[np.argmin(np.sum(errors**2, axis=-1))]
            params = minimize(
                lambda params: evaluate(params, articulate(base, params)), PARAMETERS
            )
            pose = articulate(base, params[None])[0]
            final[i, actor], projected[i, actor] = pose, pixels(pose)
            bases[actor] = pose
            objectives[actor] = depth_objective(pose, args, rays, aim, covered_ids, stance, motion,
                                                upper_motion, pelvis_motion)
        fitted = fit_together(
            bases,
            objectives,
            anchored_links[i],
            actors,
            data["observed_px"][i],
            status[i],
            axes,
            origin,
            focal,
            size,
            row.get("visible_limbs", []),
            row.get("occlusions"),
        )
        for actor, pose in fitted.items():
            final[i, actor], projected[i, actor] = pose, objectives[actor][1](pose)
    fitted = dict(data, xyz=final.astype(np.float32), projected_px=projected)
    fitted = fit_knee_trajectories(pages, fitted, first)
    fitted = fit_elbow_trajectories(pages, fitted, first)
    return fit_airborne_legs(fitted, pages, first, DEPTH_TIMESCALE)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("observations", "motion", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--from-frame", type=int, help="다시 맞출 첫 원본 프레임 번호")
    args = cli.parse_args()
    with np.load(args.motion) as original:
        result = refine(
            json.loads(args.observations.read_text()), dict(original), args.from_frame
        )
    np.savez_compressed(args.output, **result)
