"""Compare the final projected posture with independent image observations."""

import cv2
import numpy as np

import anatomy as A

# Anatomical chains and transverse axes. A row is labelled by its endpoints.
SEGMENTS = (
    (0, 8),
    (11, 14),
    (4, 1),
    (8, 10),
    (11, 12),
    (12, 13),
    (14, 15),
    (15, 16),
    (4, 5),
    (5, 6),
    (1, 2),
    (2, 3),
)


def distance_to_palm(points, pixel):
    hull = cv2.convexHull(np.asarray(points, dtype=np.float32))
    return max(0.0, -cv2.pointPolygonTest(hull, tuple(map(float, pixel)), True))


def posture_audit(projected, observed, independent, actor_ids, frames, pages):
    angles = np.full((*projected.shape[:2], len(SEGMENTS)), np.nan)
    angle_index = []
    for index, (a, b) in enumerate(SEGMENTS):
        if max(a, b) >= projected.shape[2]:
            continue
        model = projected[:, :, b] - projected[:, :, a]
        source = observed[:, :, b] - observed[:, :, a]
        known = independent[:, :, a] & independent[:, :, b]
        known &= (np.linalg.norm(model, axis=-1) > 0) & (
            np.linalg.norm(source, axis=-1) > 0
        )
        cross = source[..., 0] * model[..., 1] - source[..., 1] * model[..., 0]
        dot = np.sum(source * model, axis=-1)
        angles[..., index][known] = np.degrees(
            np.arctan2(abs(cross[known]), dot[known])
        )
        for slot, actor in enumerate(actor_ids):
            frame_ids = np.flatnonzero(np.isfinite(angles[:, slot, index]))
            if len(frame_ids):
                values = angles[frame_ids, slot, index]
                worst = frame_ids[np.argmax(values)]
                angle_index.append(
                    dict(
                        actor=int(actor),
                        joints=[a, b],
                        count=len(values),
                        median_deg=float(np.median(values)),
                        worst_frame=int(frames[worst]),
                        worst_deg=float(angles[worst, slot, index]),
                    )
                )

    slots = {int(actor): slot for slot, actor in enumerate(actor_ids)}
    contacts = []
    for frame, page in enumerate(pages):
        if page.get("interpolated"):
            continue
        for link in page.get("links", []):
            if "hands" not in link or "touch_xy" not in link:
                continue
            target = np.asarray(link["touch_xy"], dtype=float)
            if target.shape != (2,) or not np.isfinite(target).all():
                continue
            for actor, palm in link["hands"]:
                slot = slots.get(actor)
                joints = next((hand for hand in A.PALMS if hand[0] == palm), None)
                if slot is None or joints is None or max(joints) >= projected.shape[2]:
                    continue
                points = projected[frame, slot, list(joints)]
                if not np.isfinite(points).all():
                    continue
                gap = distance_to_palm(points, target)
                source_gap = None
                if independent[frame, slot, list(joints)].all():
                    source_gap = distance_to_palm(
                        observed[frame, slot, list(joints)], target
                    )
                # Range rather than a presumed contact vertex. Positive means above head centre.
                heights = []
                for other, _ in link["hands"]:
                    peer = slots.get(other)
                    if peer is None or not independent[frame, peer, 10]:
                        continue
                    head = projected[frame, peer, 10, 1]
                    if np.isfinite(head):
                        heights.append(
                            dict(
                                actor=other,
                                source_px=float(
                                    observed[frame, peer, 10, 1] - target[1]
                                ),
                                model_range_px=[
                                    float(head - points[:, 1].max()),
                                    float(head - points[:, 1].min()),
                                ],
                            )
                        )
                contacts.append(
                    dict(
                        frame=int(frames[frame]),
                        actor=actor,
                        palm=palm,
                        contact_to_palm_hull_px=gap,
                        source_contact_to_palm_hull_px=source_gap,
                        relative_to_head=heights,
                    )
                )
    return angles, angle_index, contacts


def centerline_audit(projected, actor_ids, frames, pages):
    """Compare visible shaft samples to the finite projected limb segment."""
    slots = {str(actor): slot for slot, actor in enumerate(actor_ids)}
    records = []
    for frame, page in enumerate(pages):
        if page.get("interpolated"):
            continue
        for who, lines in page.get("limb_centerlines", {}).items():
            if who not in slots:
                continue
            for line in lines:
                segment = projected[frame, slots[who], line["joints"]]
                samples = np.asarray(line["xy"], dtype=float)
                if not np.isfinite(segment).all() or len(samples) < 2:
                    continue
                a, b = segment
                direction = b - a
                axis = samples[-1] - samples[0]
                if np.linalg.norm(axis) == 0 or np.linalg.norm(direction) == 0:
                    continue
                frac = np.clip(
                    (samples - a) @ direction / (direction @ direction), 0, 1
                )
                distance = np.linalg.norm(
                    samples - (a + frac[:, None] * direction), axis=1
                )
                angle = np.degrees(
                    np.arctan2(
                        abs(axis[0] * direction[1] - axis[1] * direction[0]),
                        abs(axis @ direction),
                    )
                )
                records.append(
                    dict(
                        frame=int(frames[frame]),
                        actor=int(who),
                        joints=line["joints"],
                        angle_deg=float(angle),
                        sample_distance_px=float(np.mean(distance)),
                    )
                )
    return records


def shoe_axis_audit(projected, actor_ids, frames, pages):
    """Compare both ends of each visible shoe against each single model foot."""
    from shoe_tracks import feature_position

    slots = {int(actor): slot for slot, actor in enumerate(actor_ids)}
    records = []
    for frame, page in enumerate(pages):
        if page.get("interpolated"):
            continue
        shoes = {}
        for item in page.get("shoe_tracks", ()):
            if item["feature"] in ("heel", "tip"):
                shoes.setdefault((item["actor"], item["track"]), {})[
                    item["feature"]
                ] = item["xy"]
        for (actor, name), marks in shoes.items():
            if actor not in slots or not {"heel", "tip"} <= marks.keys():
                continue
            heel, tip = np.array([marks["heel"], marks["tip"]], dtype=float)
            axis = tip - heel
            if not np.isfinite(axis).all() or not np.any(axis):
                continue
            candidates = []
            for side, foot in zip(("left", "right"), A.FEET):
                if max(foot) >= projected.shape[2]:
                    continue
                points = projected[frame, slots[actor], list(foot)]
                q, r = feature_position(points, "heel"), feature_position(points, "tip")
                d = r - q
                if not np.isfinite(d).all() or not np.any(d):
                    continue
                angle = np.degrees(
                    np.arctan2(abs(axis[0] * d[1] - axis[1] * d[0]), axis @ d)
                )
                candidates.append(
                    dict(
                        side=side,
                        heel_px=float(np.linalg.norm(q - heel)),
                        tip_px=float(np.linalg.norm(r - tip)),
                        direction_error_deg=float(angle),
                    )
                )
            records.append(
                dict(
                    frame=int(frames[frame]),
                    actor=actor,
                    track=name,
                    candidates=candidates,
                )
            )
    return records
