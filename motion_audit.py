"""Report evidence and motion changes for inspection, without judging correctness."""

import argparse
import json
from pathlib import Path

import numpy as np

import anatomy as A
from posture_audit import SEGMENTS, centerline_audit, posture_audit, shoe_axis_audit


def spans(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(start), int(end - 1)) for start, end in boundaries.reshape(-1, 2)]


def ranked(values, frames, limit=5):
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return []
    top = valid[np.argsort(values[valid])[::-1][:limit]]
    return [{"frame": int(frames[i]), "value": round(float(values[i]), 3)} for i in top]


def audit(data, pages):
    """Return a full per-frame measurement table and an inspection index.

    Position differences are recorded at the later frame. Missing values mean
    the relevant observation is unavailable, not that movement was zero.
    Gaps are split at shots and inactive dancers. A gap is unobserved evidence,
    which may include occlusion, off-screen motion or a missing annotation.
    """
    projected = np.asarray(data["projected_px"], dtype=float)
    observed = np.asarray(data["observed_px"], dtype=float)
    xyz = np.asarray(data["xyz"], dtype=float)
    status = np.asarray(data["status"])
    count, actors, joints = status.shape
    if len(pages) != count:
        raise ValueError("관측 기록과 모형의 프레임 수가 다릅니다.")
    frames = np.asarray(data.get("source_frame", np.arange(count)))
    actor_ids = np.asarray(data.get("actor_ids", np.arange(actors)))
    direct = np.asarray(data.get("direct_frame", np.ones(count, bool)), dtype=bool)
    # 1 independently marked, 2 tracked and reviewed, 3 machine proposal,
    # 4 interpolated. Older files may not record origin at all.
    origin = np.asarray(
        data.get("landmark_origin", np.zeros(status.shape, dtype=np.uint8))
    )
    active = np.isfinite(xyz[:, :, 0]).all(axis=-1)
    observed_mask = (
        (status > 0) & direct[:, None, None] & np.isfinite(observed).all(axis=-1)
    )
    valid_model = np.isfinite(projected).all(axis=-1)
    transition = active[1:] & active[:-1]
    cuts = np.asarray(data.get("cuts", [0]), dtype=int)
    transition[np.isin(np.arange(1, count), cuts)] = False
    step_ok = transition[:, :, None] & valid_model[1:] & valid_model[:-1]
    source_ok = step_ok & observed_mask[1:] & observed_mask[:-1]

    def steps(points, valid):
        result = np.full((count, actors, joints), np.nan)
        difference = np.linalg.norm(np.diff(points, axis=0), axis=-1)
        result[1:] = np.where(valid, difference, np.nan)
        return result

    motion = steps(projected, step_ok)
    source_motion = steps(observed, source_ok)
    world_motion = steps(
        xyz, step_ok & np.isfinite(xyz[1:]).all(-1) & np.isfinite(xyz[:-1]).all(-1)
    )
    excess = motion - source_motion
    error = np.where(
        observed_mask & valid_model,
        np.linalg.norm(projected - observed, axis=-1),
        np.nan,
    )
    acceleration = np.full_like(motion, np.nan)
    valid_acc = step_ok[1:] & step_ok[:-1]
    acceleration[2:] = np.where(
        valid_acc, np.linalg.norm(np.diff(projected, n=2, axis=0), axis=-1), np.nan
    )
    world_acceleration = np.full_like(motion, np.nan)
    world_acceleration[2:] = np.where(
        valid_acc,
        np.linalg.norm(np.diff(xyz, n=2, axis=0), axis=-1) * float(data["fps"]) ** 2,
        np.nan,
    )
    # Flow is image-motion evidence, not a joint annotation. Compare vectors,
    # so equally fast movement in opposite directions is still visible.
    flow = np.asarray(
        data.get("source_flow_px", np.full((*status.shape, 2), np.nan)), dtype=float
    )
    if flow.shape != (*status.shape, 2):
        raise ValueError("원본 영상 움직임과 관절 배열의 크기가 다릅니다.")
    flow_valid = np.isfinite(flow[1:]).all(axis=-1)
    source_flow_error = np.full_like(motion, np.nan)
    model_flow_error = np.full_like(motion, np.nan)
    source_flow_error[1:] = np.where(
        source_ok & flow_valid,
        np.linalg.norm(np.diff(observed, axis=0) - flow[1:], axis=-1),
        np.nan,
    )
    model_flow_error[1:] = np.where(
        step_ok & flow_valid,
        np.linalg.norm(np.diff(projected, axis=0) - flow[1:], axis=-1),
        np.nan,
    )

    contact = np.zeros((count, actors, joints), dtype=bool)
    actor_to_slot = {int(value): index for index, value in enumerate(actor_ids)}
    for i, page in enumerate(pages):
        for actor, marks in page.get("floor_contacts", {}).items():
            if int(actor) in actor_to_slot:
                for joint in marks:
                    if 0 <= int(joint) < joints:
                        contact[i, actor_to_slot[int(actor)], int(joint)] = True
    contact_height = np.where(contact, xyz[..., 2], np.nan)
    contact_motion = np.full_like(motion, np.nan)
    contact_motion[1:] = np.where(
        contact[1:] & contact[:-1] & step_ok, world_motion[1:], np.nan
    )
    # Conditional reach test for independently marked sole contact. The ray
    # uses the current camera and ground plane; the ankle target additionally
    # holds the current sole-to-ankle orientation fixed. A contradiction can
    # arise in any of these estimates, the hip position, or the observation.
    contact_reach_excess = np.full_like(motion, np.nan)
    contact_geometry = []
    camera_keys = ("camera_origin", "camera_axes", "focal", "size")
    if all(key in data for key in camera_keys):
        for i, page in enumerate(pages):
            for actor, marked in page.get("floor_contacts", {}).items():
                if int(actor) not in actor_to_slot:
                    continue
                a = actor_to_slot[int(actor)]
                marks = page.get("actors", {}).get(actor, {})
                nondirect = set(page.get("machine_proposals", {}).get(actor, ()))
                nondirect.update(page.get("tracked_and_reviewed", {}).get(actor, ()))
                nondirect.update(page.get("interpolated_landmarks", {}).get(actor, ()))
                for j in marked:
                    j = int(j)
                    if j >= joints or j < 0 or str(j) not in marks or j in nondirect:
                        continue
                    if "landmark_origin" in data and origin[i, a, j] != 1:
                        continue
                    mark = marks[str(j)]
                    if len(mark) != 3 or mark[2] not in ("visible", "contour"):
                        continue
                    side = next((s for s, foot in enumerate(A.FEET) if j in foot), None)
                    if side is None:
                        continue
                    hip, knee, ankle = ((4, 5, 6), (1, 2, 3))[side]
                    coords = xyz[i, a, [hip, knee, ankle, j]]
                    origin_camera = np.asarray(data["camera_origin"][i], float)
                    axes = np.asarray(data["camera_axes"][i], float)
                    scale = float(data["focal"][i]) * float(data["size"][0])
                    if (
                        not np.isfinite(coords).all()
                        or not np.isfinite(scale)
                        or scale <= 0
                    ):
                        continue
                    uv = (
                        np.asarray(mark[:2], dtype=float) - np.asarray(data["size"]) / 2
                    ) / scale
                    direction = axes @ np.array([uv[0], 1.0, -uv[1]])
                    if not np.isfinite(direction).all() or abs(direction[2]) < 1e-10:
                        continue
                    distance = -origin_camera[2] / direction[2]
                    if not np.isfinite(distance) or distance <= 0:
                        continue
                    foot_on_floor = origin_camera + distance * direction
                    target_ankle = foot_on_floor + coords[2] - coords[3]
                    required = float(np.linalg.norm(target_ankle - coords[0]))
                    available = float(
                        np.linalg.norm(coords[1] - coords[0])
                        + np.linalg.norm(coords[2] - coords[1])
                    )
                    excess_reach = max(0.0, required - available)
                    contact_reach_excess[i, a, j] = excess_reach
                    contact_geometry.append(
                        {
                            "frame": int(frames[i]),
                            "actor": int(actor_ids[a]),
                            "joint": j,
                            "observed_px": [float(x) for x in mark[:2]],
                            "ground_intersection_m": [
                                round(float(x), 5) for x in foot_on_floor
                            ],
                            "required_hip_to_ankle_m": round(required, 5),
                            "available_leg_length_m": round(available, 5),
                            "reach_excess_m": round(excess_reach, 5),
                        }
                    )
    contact_geometry.sort(key=lambda item: item["reach_excess_m"], reverse=True)
    # These compare each person's own left and right landmarks in the image.
    # Either order can be correct in a dance; disagreement is a review cue.
    leg_pairs = ((4, 1), (5, 2), (6, 3))
    order_disagreement = np.full((count, actors, len(leg_pairs)), -1, dtype=np.int8)
    for n, (left, right) in enumerate(leg_pairs):
        if max(left, right) >= joints:
            continue
        source_dx = observed[:, :, left, 0] - observed[:, :, right, 0]
        model_dx = projected[:, :, left, 0] - projected[:, :, right, 0]
        known = (
            observed_mask[:, :, left]
            & observed_mask[:, :, right]
            & valid_model[:, :, left]
            & valid_model[:, :, right]
            & (source_dx != 0)
            & (model_dx != 0)
        )
        order_disagreement[:, :, n][known] = source_dx[known] * model_dx[known] < 0
    directions, direction_index, hand_contacts = posture_audit(
        projected, observed, observed_mask & (origin == 1), actor_ids, frames, pages
    )
    table = dict(
        segment_joints=np.asarray(SEGMENTS),
        segment_direction_error_deg=directions,
        frame=frames,
        actor_ids=actor_ids,
        observed=observed_mask,
        landmark_origin=origin,
        projected_px=projected,
        observed_px=observed,
        source_flow_px=flow,
        observed_flow_difference_px=source_flow_error,
        model_flow_difference_px=model_flow_error,
        displacement_px=motion,
        observed_displacement_px=source_motion,
        excess_displacement_px=excess,
        acceleration_px=acceleration,
        acceleration_m_s2=world_acceleration,
        reprojection_error_px=error,
        displacement_m=world_motion,
        floor_contact=contact,
        contact_height_m=contact_height,
        contact_displacement_m=contact_motion,
        contact_reach_excess_m=contact_reach_excess,
        left_right_order_disagreement=order_disagreement,
    )

    people = []
    shot_boundaries = sorted(set([0, count, *[int(c) for c in cuts if 0 <= c < count]]))
    for a in range(actors):
        joint_reports = []
        for j in range(joints):
            gaps = []
            for begin, end in zip(shot_boundaries, shot_boundaries[1:]):
                missing = active[begin:end, a] & ~observed_mask[begin:end, a, j]
                for lo, hi in spans(missing):
                    lo += begin
                    hi += begin
                    before = (
                        lo - 1 if lo > begin and observed_mask[lo - 1, a, j] else None
                    )
                    after = (
                        hi + 1 if hi + 1 < end and observed_mask[hi + 1, a, j] else None
                    )
                    gaps.append(
                        {
                            "from": int(frames[lo]),
                            "to": int(frames[hi]),
                            "before": None if before is None else int(frames[before]),
                            "after": None if after is None else int(frames[after]),
                        }
                    )
            record = {
                "joint": j,
                "name": A.NAMES[j] if j < len(A.NAMES) else str(j),
                "observed_frames": int(observed_mask[:, a, j].sum()),
                "observation_origin_counts": {
                    str(k): int((observed_mask[:, a, j] & (origin[:, a, j] == k)).sum())
                    for k in range(5)
                },
                "unobserved_spans": gaps,
            }
            for name in (
                "acceleration_m_s2",
                "displacement_px",
                "observed_displacement_px",
                "observed_flow_difference_px",
                "model_flow_difference_px",
                "excess_displacement_px",
                "acceleration_px",
                "reprojection_error_px",
                "displacement_m",
                "contact_height_m",
                "contact_displacement_m",
                "contact_reach_excess_m",
            ):
                record[name + "_largest"] = ranked(np.abs(table[name][:, a, j]), frames)
            joint_reports.append(record)
        orders = []
        for n, (left, right) in enumerate(leg_pairs):
            intervals = []
            for begin, end in zip(shot_boundaries, shot_boundaries[1:]):
                for lo, hi in spans(order_disagreement[begin:end, a, n] == 1):
                    intervals.append(
                        {"from": int(frames[begin + lo]), "to": int(frames[begin + hi])}
                    )
            orders.append({"joints": [left, right], "intervals": intervals})
        contact_spans = []
        for j in range(joints):
            for begin, end in zip(shot_boundaries, shot_boundaries[1:]):
                for lo, hi in spans(contact[begin:end, a, j]):
                    contact_spans.append(
                        {
                            "joint": j,
                            "from": int(frames[begin + lo]),
                            "to": int(frames[begin + hi]),
                        }
                    )
        people.append(
            {
                "actor": int(actor_ids[a]),
                "joints": joint_reports,
                "left_right_order_disagreements": orders,
                "recorded_contact_spans": contact_spans,
            }
        )
    # A pairwise disagreement identifies both annotated frames for inspection.
    # It does not identify which one is wrong, and flow can follow clothing or
    # background instead of the joint.
    candidates = []
    for i, a, j in np.argwhere(np.isfinite(source_flow_error)):
        candidates.append(
            {
                "previous_frame": int(frames[i - 1]),
                "frame": int(frames[i]),
                "actor": int(actor_ids[a]),
                "joint": int(j),
                "difference_px": round(float(source_flow_error[i, a, j]), 3),
            }
        )
    candidates.sort(key=lambda item: item["difference_px"], reverse=True)
    return table, {
        "meaning": "수치는 원본과 모형의 대조가 필요한 위치를 찾는 자료이며 정확성 판정이 아닙니다.",
        "fps": float(data["fps"]),
        "frames": count,
        "source_flow_available": bool(np.isfinite(flow).all(axis=-1).any()),
        "source_review_priority": candidates,
        "contact_reach_geometry": contact_geometry,
        "segment_direction": direction_index,
        "limb_centerline_projection": centerline_audit(
            projected, actor_ids, frames, pages
        ),
        "hand_contact_projection": hand_contacts,
        "shoe_axis_projection": shoe_axis_audit(projected, actor_ids, frames, pages),
        "conflicting_hand_links": [
            {"frame": int(frames[frame]), "link_index": int(link_index)}
            for frame, link_index in data.get("conflicting_hand_links", [])
        ],
        "shoe_ground_conflicts": [
            {
                "frame": int(frames[i]),
                "actor": int(actor_ids[a]),
                "side": ("left", "right")[side],
                "reason": (
                    "ray_outside_reach"
                    if data["ground_pin_conflict"][i, a, side] == 1
                    else "incompatible_shoe_features"
                ),
            }
            for i, a, side in np.argwhere(
                data.get("ground_pin_conflict", np.zeros((count, actors, 2), bool))
            )
        ],
        "contact_reach_interpretation": (
            "접지 관측과 현재 카메라·바닥·골반·다리 길이·구두 방향을 동시에 고정한 조건의 "
            "도달 거리입니다. 초과가 있으면 이 조건 중 하나 이상이 맞지 않음을 뜻하며 "
            "어느 조건이나 관측이 틀렸는지는 이 수치만으로 정할 수 없습니다."
        ),
        "people": people,
    }


def save_audit(run, data, pages):
    table, report = audit(data, pages)
    np.savez_compressed(run / "motion-audit.npz", **table)
    (run / "motion-audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    from dance import observations

    job = json.loads((args.run / "job.json").read_text())
    pages, _ = observations(job, args.run)
    with np.load(args.run / "motion.npz") as data:
        save_audit(args.run, data, pages)
    print(f"{args.run / 'motion-audit.json'}\n{args.run / 'motion-audit.npz'}")


if __name__ == "__main__":
    main()
