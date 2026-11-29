"""Create per-person source and projected-skeleton comparisons for manual review."""

from pathlib import Path
import textwrap

import cv2
import numpy as np

import anatomy as A

PARTS = {
    "full": tuple(range(len(A.NAMES))),
    "head": (8, 9, 10, 25, 26, 27),
    "trunk": (0, 1, 4, 7, 8, 9, 17, 18, 19, 20, 21, 22, 23, 24),
    "left_arm": (8, 11, 12, 13, 19, 28, 29, 30),
    "right_arm": (8, 14, 15, 16, 20, 35, 36, 37),
    "left_leg": (0, 4, 5, 6, 31, 32, 33, 34),
    "right_leg": (0, 1, 2, 3, 38, 39, 40, 41),
}

# OpenCV uses blue-green-red.
COLORS = {
    "visible": (0, 220, 0),
    "contour": (0, 220, 255),
    "machine": (0, 120, 255),
    "tracked": (255, 90, 220),
    "interpolated": (180, 180, 180),
}


def origin(page, who, joint, state):
    for field, name in (
        ("machine_proposals", "machine"),
        ("tracked_and_reviewed", "tracked"),
        ("interpolated_landmarks", "interpolated"),
    ):
        if joint in page.get(field, {}).get(who, []):
            return name
    return state


def crop_bounds(source, projected, size):
    points = [p for p in (*source, *projected) if np.isfinite(p).all()]
    if not points:
        return 0, 0, size[0], size[1]
    points = np.asarray(points)
    low, high = np.min(points, axis=0), np.max(points, axis=0)
    margin = np.maximum((high - low) * 0.22, 40)
    low = np.maximum(np.floor(low - margin), 0).astype(int)
    high = np.minimum(np.ceil(high + margin), size).astype(int)
    if np.any(high <= low):
        return 0, 0, size[0], size[1]
    return low[0], low[1], high[0], high[1]


def crosshair(image, point, color, label, occupied):
    x, y = np.rint(point).astype(int)
    cv2.circle(image, (x, y), 4, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), 3, color, -1, cv2.LINE_AA)
    (width, height), _ = cv2.getTextSize(str(label), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    candidates = [
        (x + 5, y - 4),
        (x + 5, y + 13),
        (x - width - 5, y - 4),
        (x - width - 5, y + 13),
        (x + 5, y - 18),
        (x + 5, y + 27),
    ]
    chosen = candidates[0]
    for tx, ty in candidates:
        box = (tx - 2, ty - height - 2, tx + width + 2, ty + 3)
        if all(
            box[2] < other[0]
            or box[0] > other[2]
            or box[3] < other[1]
            or box[1] > other[3]
            for other in occupied
        ):
            chosen = (tx, ty)
            break
    tx, ty = chosen
    occupied.append((tx - 2, ty - height - 2, tx + width + 2, ty + 3))
    cv2.putText(
        image,
        str(label),
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        str(label),
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        color,
        1,
        cv2.LINE_AA,
    )


def interaction_view(output, frame, page, image, projected, ids):
    """Keep the unmarked source and both bodies in exactly the same crop."""
    overlay = image.copy()
    all_points = []
    colors = ((40, 200, 255), (255, 200, 40), (80, 230, 100), (220, 130, 255))
    for who, marks in page["actors"].items():
        if int(who) not in ids:
            continue
        slot = ids.index(int(who))
        points = projected[slot]
        all_points.extend(points)
        all_points.extend(np.asarray(value[:2]) for value in marks.values())
        for child, parent in enumerate(A.PARENT):
            if parent < 0 or not np.isfinite(points[[child, parent]]).all():
                continue
            a, b = np.rint(np.clip(points[[child, parent]], -100000, 100000)).astype(
                int
            )
            cv2.line(overlay, a, b, colors[slot % len(colors)], 2, cv2.LINE_AA)
    for link in page.get("links", []):
        if "hands" in link and "touch_xy" in link:
            pixel = np.asarray(link["touch_xy"])
            if pixel.shape == (2,) and np.isfinite(pixel).all():
                all_points.append(pixel)
                cv2.drawMarker(
                    overlay,
                    tuple(np.rint(pixel).astype(int)),
                    (255, 255, 255),
                    cv2.MARKER_CROSS,
                    15,
                    2,
                )
    h, w = image.shape[:2]
    x0, y0, x1, y1 = crop_bounds(all_points, [], np.array([w, h]))
    panel = np.vstack([view[y0:y1, x0:x1] for view in (image, overlay)])
    path = output / f"{frame:08}-interaction.jpg"
    if not cv2.imwrite(str(path), panel):
        raise OSError(f"인물 관계 비교 이미지 저장 실패: {path}")
    return path


def make_details(run, frame, page, data, image, part):
    output = Path(run) / "comparisons" / "details"
    output.mkdir(parents=True, exist_ok=True)
    ids = list(map(int, data["actor_ids"]))
    joints = PARTS[part]
    size = np.asarray([image.shape[1], image.shape[0]])
    paths = []
    for who, marks in page["actors"].items():
        if int(who) not in ids:
            continue
        projection = data["projected_px"][frame, ids.index(int(who))]
        observed = {
            int(j): np.asarray(value[:2], dtype=float)
            for j, value in marks.items()
            if int(j) in joints
        }
        for j in tuple(observed):
            if not np.isfinite(observed[j]).all():
                del observed[j]
        projected = {
            j: np.clip(projection[j], -100000, 100000)
            for j in joints
            if np.isfinite(projection[j]).all()
        }
        bounds = crop_bounds(list(observed.values()), list(projected.values()), size)
        x0, y0, x1, y1 = bounds
        panels = []
        hidden = sorted(
            {
                j
                for region in page.get("occlusions", {}).get(who, [])
                for j in region.get("joints", [])
                if j in joints and j not in observed
            }
        )
        unmarked = sorted(set(joints) - set(observed) - set(hidden))
        for is_model in (False, True):
            panel = image.copy()
            occupied = []
            if is_model:
                for child in joints:
                    parent = A.PARENT[child]
                    if parent in projected and child in projected:
                        a = tuple(np.rint(projected[parent]).astype(int))
                        b = tuple(np.rint(projected[child]).astype(int))
                        cv2.line(panel, a, b, (0, 0, 0), 5, cv2.LINE_AA)
                        cv2.line(panel, a, b, (255, 255, 0), 2, cv2.LINE_AA)
                for j, point in projected.items():
                    crosshair(panel, point, (255, 255, 0), j, occupied)
            else:
                for j, point in observed.items():
                    value = marks[str(j)]
                    color = COLORS.get(origin(page, who, j, value[2]), (255, 255, 255))
                    crosshair(panel, point, color, j, occupied)
            panel = panel[y0:y1, x0:x1]
            panels.append(panel)
        scale = min(
            1.8, 700 / max(1, panels[0].shape[1]), 900 / max(1, panels[0].shape[0])
        )
        panels = [
            cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            for panel in panels
        ]
        h, w = panels[0].shape[:2]
        width = max(480, w)
        panels = [
            cv2.copyMakeBorder(
                panel, 0, 0, 0, width - w, cv2.BORDER_CONSTANT, value=(25, 25, 25)
            )
            for panel in panels
        ]
        lines = []
        for label, values in (("Hidden: ", hidden), ("Unmarked: ", unmarked)):
            lines.extend(
                textwrap.wrap(label + ",".join(map(str, values)), width=65) or [label]
            )
        header = np.full((32 + 17 * len(lines), 2 * width, 3), 25, np.uint8)
        cv2.putText(
            header,
            f"SOURCE actor {who} frame {frame} {part}",
            (5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            header,
            "MODEL",
            (width + 5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        for row, line in enumerate(lines):
            cv2.putText(
                header,
                line,
                (5, 35 + 17 * row),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
        path = output / f"{frame:08}-actor-{who}-{part}.jpg"
        if not cv2.imwrite(str(path), np.vstack((header, np.hstack(panels)))):
            raise OSError(f"확대 비교 이미지 저장 실패: {path}")
        paths.append(path)
    if part == "full" and len(page["actors"]) > 1:
        paths.append(
            interaction_view(
                output, frame, page, image, data["projected_px"][frame], ids
            )
        )
    return paths
