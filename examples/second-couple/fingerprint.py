"""Compare representative decoded images without depending on video container bytes."""
import cv2
import numpy as np


def fingerprint(video, indices):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError('영상을 열 수 없습니다.')
    result = []
    try:
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'영상 프레임을 읽을 수 없습니다: {i}')
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
            values = cv2.dct(np.float32(small))[:8, :8].flatten()[1:]
            bits = values > np.median(values)
            result.append(''.join('1' if b else '0' for b in bits))
    finally:
        cap.release()
    return result


def mismatch(reference, actual, limit=8):
    if len(reference) != len(actual):
        return True
    return any(len(a) != 63 or len(b) != 63 or sum(x != y for x, y in zip(a, b)) > limit
               for a, b in zip(reference, actual))
