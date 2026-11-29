"""Independent image displacement evidence for adjacent annotated frames."""

import cv2
import numpy as np


def image_motion(video, data):
    cap = cv2.VideoCapture(str(video))
    count, actors, joints = data["status"].shape
    result = np.full((count, actors, joints, 2), np.nan, np.float32)
    cuts = set(data["cuts"])
    previous = None
    try:
        for i in range(count):
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"원본의 {i}번 장을 읽을 수 없습니다.")
            h, w = frame.shape[:2]
            scale = min(1.0, 960 / w)
            image = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale
            )
            if previous is not None and i not in cuts:
                estimates = []
                for t, first, last, sign in (
                    (i - 1, previous, image, 1),
                    (i, image, previous, -1),
                ):
                    points = data["observed_px"][t].reshape(-1, 2)
                    valid = np.isfinite(points).all(axis=1)
                    valid &= np.isin(data["landmark_origin"][t].ravel(), (1, 2))
                    displacement = np.full_like(points, np.nan)
                    if valid.any():
                        seeds = np.ascontiguousarray(
                            points[valid] * scale, dtype=np.float32
                        )
                        options = dict(winSize=(21, 21), maxLevel=3)
                        tracked, status, error = cv2.calcOpticalFlowPyrLK(
                            first, last, seeds, None, **options
                        )
                        returned, back_status, _ = cv2.calcOpticalFlowPyrLK(
                            last, first, tracked, None, **options
                        )
                        # Require reverse agreement and a locally similar patch. No
                        # tracking through cuts and no promotion to a directly seen point.
                        good = (status[:, 0] & back_status[:, 0]).astype(bool)
                        good &= np.linalg.norm(returned - seeds, axis=1) < 1.0
                        good &= error[:, 0] < 20.0
                        displacement[np.flatnonzero(valid)[good]] = (
                            sign * (tracked[good] - seeds[good]) / scale
                        )
                    estimates.append(displacement)
                forward, backward = estimates
                both = np.isfinite(forward[:, 0]) & np.isfinite(backward[:, 0])
                move = np.where(np.isfinite(forward), forward, backward)
                move[both] = (forward[both] + backward[both]) / 2
                move[
                    both & (np.linalg.norm(forward - backward, axis=1) > 5 / scale)
                ] = np.nan
                result[i] = move.reshape(actors, joints, 2)
            previous = image
    finally:
        cap.release()
    return result
