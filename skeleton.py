import numpy as np

NAMES = (
    "골반 중심",
    "오른 고관절",
    "오른 무릎",
    "오른 발목",
    "왼 고관절",
    "왼 무릎",
    "왼 발목",
    "척추",
    "가슴",
    "목",
    "머리",
    "왼 어깨",
    "왼 팔꿈치",
    "왼 손목",
    "오른 어깨",
    "오른 팔꿈치",
    "오른 손목",
)
PARENT = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15]
# Neutral mannequin, in metres, looking towards Blender's front view.
REST = np.array(
    [
        (0, 0, 0),
        (-0.10, 0, 0),
        (-0.10, -0.02, -0.425),
        (-0.10, 0, -0.85),
        (0.10, 0, 0),
        (0.10, -0.02, -0.425),
        (0.10, 0, -0.85),
        (0, 0, 0.20),
        (0, 0, 0.43),
        (0, 0, 0.56),
        (0, 0, 0.72),
        (0.19, 0, 0.43),
        (0.42, 0, 0.28),
        (0.61, 0, 0.12),
        (-0.19, 0, 0.43),
        (-0.42, 0, 0.28),
        (-0.61, 0, 0.12),
    ],
    dtype=float,
)
# The camera sees the subject's left arm to its right when the subject faces it.
COCO = np.array([12, 14, 16, 11, 13, 15, 5, 7, 9, 6, 8, 10])
JOINT = np.array([1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16])
COLORS = [
    "55ddd0",
    "ffad66",
    "9baeff",
    "f28ca8",
    "b8de79",
    "e0abff",
    "f4db6f",
    "6bc2fa",
    "e99d8f",
    "a6c4ad",
    "b0a1ef",
    "7fdb8d",
]
