"""Reconcile explicit image and interaction evidence after trajectory fitting."""

import numpy as np

import anatomy as A
from direct_frame_pose import CONTOUR_ERROR_PX, VISIBLE_ERROR_PX


def filter_conflicting_hand_links(page):
    """Exclude inconsistent hand-contact annotations and retain their indices."""
    accepted, rejected = [], []
    for index, link in enumerate(page.get("links", ())):
        conflict = False
        if "hands" in link and "touch_xy" in link:
            target = np.asarray(link["touch_xy"], dtype=float)
            for actor, joint in link["hands"]:
                who = str(actor)
                marks = page.get("actors", {}).get(who, {})
                mark = marks.get(str(joint))
                excluded = set(page.get("machine_proposals", {}).get(who, ()))
                excluded.update(page.get("interpolated_landmarks", {}).get(who, ()))
                if mark is None or joint in excluded:
                    continue
                hand = next((palm for palm in A.PALMS if palm[0] == joint), None)
                if hand is None:
                    continue
                center = np.asarray(mark[:2], dtype=float)
                related = [
                    marks[str(j)]
                    for j in (*hand[1:], 13 if hand == A.PALMS[0] else 16)
                    if str(j) in marks and j not in excluded
                ]
                if not related:
                    continue
                radius = max(
                    np.linalg.norm(np.asarray(item[:2]) - center) for item in related
                )
                sigma = VISIBLE_ERROR_PX if mark[2] == "visible" else CONTOUR_ERROR_PX
                if np.linalg.norm(center - target) > radius + 3 * sigma:
                    conflict = True
        (rejected if conflict else accepted).append(index if conflict else link)
    return accepted, rejected


def prepare_observations(pages):
    """Separate inconsistent contact annotations while retaining their source indices."""
    usable_pages, conflicts = [], []
    for row in pages:
        excluded = row.get("untrusted_landmarks", {})
        if excluded:
            actors = {who: dict(marks) for who, marks in row["actors"].items()}
            for who, joints in excluded.items():
                for joint in joints:
                    actors.get(who, {}).pop(str(joint), None)
            cleaned = dict(row, actors=actors)
        else:
            cleaned = row
        if cleaned.get("interpolated"):
            usable, rejected = [], []
        else:
            usable, rejected = filter_conflicting_hand_links(cleaned)
        conflicts.extend((row["frame"], index) for index in rejected)
        usable_pages.append(
            dict(cleaned, links=usable)
            if rejected or cleaned.get("interpolated")
            else cleaned
        )
    return usable_pages, np.asarray(conflicts, dtype=np.int32).reshape(-1, 2)


def resolved_shoe_centerlines(data, pages):
    """Map a traced shaft to anatomy only when source evidence supports the shoe identity."""
    names = data.get("shoe_track_name")
    status = data.get("shoe_track_assignment_status")
    if names is None or status is None:
        return pages
    actor_slots = {int(actor): slot for slot, actor in enumerate(data["actor_ids"])}
    result = []
    for frame, page in enumerate(pages):
        entries = page.get("shoe_limb_centerlines", ())
        if not entries:
            result.append(page)
            continue
        lines = {
            actor: list(values)
            for actor, values in page.get("limb_centerlines", {}).items()
        }
        for entry in entries:
            actor = int(entry["actor"])
            slot = actor_slots.get(actor)
            if slot is None:
                continue
            matches = [
                side
                for side in (0, 1)
                if status[frame, slot, side] == 2
                and names[frame, slot, side] == str(entry["track"])
            ]
            if len(matches) != 1:
                continue
            joints = ([5, 6], [2, 3])[matches[0]]
            lines.setdefault(str(actor), []).append(
                {"joints": joints, "xy": entry["xy"], "sigma_px": entry["sigma_px"]}
            )
        result.append(dict(page, limb_centerlines=lines))
    return result


def fit_final_observations(data, pages, evidence_pages=None):
    """Reconcile recorded interaction and limb shafts over uninterrupted shots."""
    from interaction_sequence import fit_interaction_sequences
    from centerline_sequence import fit_centerline_sequences
    from ray_contact_sequence import fit_ray_contacts
    from shoe_pose_sequence import fit_shoe_pose_sequences

    source = evidence_pages if evidence_pages is not None else pages
    trusted = data["status"].copy()
    slots = {int(actor): slot for slot, actor in enumerate(data["actor_ids"])}
    for frame, page in enumerate(source):
        for actor, joints in page.get("untrusted_landmarks", {}).items():
            if int(actor) in slots:
                trusted[frame, slots[int(actor)], joints] = 0
    working = dict(data, status=trusted)
    result = fit_interaction_sequences(working, pages)
    result = fit_ray_contacts(result, source)
    result = fit_centerline_sequences(result, resolved_shoe_centerlines(result, pages))
    result = fit_shoe_pose_sequences(result, pages)
    result["status"] = data["status"]
    return result
