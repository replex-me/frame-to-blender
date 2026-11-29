"""Level a single shot with vertical lines outside the dancers' silhouettes."""

import cv2
import numpy as np
from scipy.optimize import least_squares


def vertical_direction(normals, lengths):
    """Robust intersection of the planes containing projected stage uprights."""
    normals = np.asarray(normals)
    if len(normals) < 8:
        return None
    weights = np.minimum(lengths, 100)

    def residual(tilt):
        up = np.r_[tilt, 1.0]
        return weights * (normals @ up) / np.linalg.norm(up)

    solution = least_squares(residual, np.zeros(2), loss="soft_l1", f_scale=0.6)
    up = np.r_[solution.x, 1.0]
    aligned = np.abs(residual(solution.x)) < 2.0
    if aligned.sum() < 8 or np.linalg.matrix_rank(normals[aligned, :2], tol=0.07) < 2:
        return None
    return up / np.linalg.norm(up)


def orientation(video, pages, axes, focal, size, fps):
    """Measure gravity independently of the body using line segments in sampled images."""
    if len(pages) < 3:
        return None
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"원본 영상을 열 수 없습니다. {video}")
    detect = cv2.createLineSegmentDetector()
    width, height = size
    scale = min(1.0, 960 / width)
    normals, lengths = [], []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pages[0]["frame"])
        for i, page in enumerate(pages):
            if not cap.grab():
                raise OSError(
                    f"무대 배경 판독 중 원본 {page['frame']}번을 읽지 못했습니다."
                )
            if i % max(1, round(fps / 3)):
                continue
            ok, frame = cap.retrieve()
            if not ok or frame.shape[1::-1] != (width, height):
                raise ValueError("무대 배경과 관절 자료의 해상도가 다릅니다.")
            gray = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )
            boxes = []
            for marks in page["actors"].values():
                points = np.asarray([point[:2] for point in marks.values()]) * scale
                if not len(points):
                    continue
                margin = 0.1 * np.ptp(points, axis=0) + 4
                boxes.append((points.min(axis=0) - margin, points.max(axis=0) + margin))
            lines = detect.detect(gray)[0]
            if lines is None:
                continue
            for pair in lines.reshape(-1, 2, 2):
                dx, dy = pair[1] - pair[0]
                if abs(dx) > 0.23 * abs(dy) or abs(dy) < 0.055 * gray.shape[0]:
                    continue
                if any(
                    np.all(pair.max(axis=0) >= lo) and np.all(pair.min(axis=0) <= hi)
                    for lo, hi in boxes
                ):
                    continue
                uv = (pair / scale - size / 2) / (focal[i] * width)
                rays = np.column_stack((uv[:, 0], np.ones(2), -uv[:, 1])) @ axes[i].T
                normal = np.cross(*rays)
                normals.append(normal / np.linalg.norm(normal))
                lengths.append(np.hypot(dx, dy))
    finally:
        cap.release()
    return vertical_direction(normals, lengths)
