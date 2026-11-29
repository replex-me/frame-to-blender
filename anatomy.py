"""Landmark definitions shared by the kinematic rig and its viewers."""

import numpy as np
from skeleton import NAMES as CORE, PARENT as CORE_PARENT, REST as CORE_REST

JOINT_RADIUS = 0.019
HEAD_RADIUS = 0.073
LIMB_RADIUS = {
    (11, 12): 0.036,
    (12, 13): 0.026,
    (14, 15): 0.036,
    (15, 16): 0.026,
    (1, 2): 0.046,
    (2, 3): 0.035,
    (4, 5): 0.046,
    (5, 6): 0.035,
}


def joint_surface_radius(joint):
    """Outermost rounded segment end or joint marker at the specified joint."""
    marker = HEAD_RADIUS if joint == 10 else JOINT_RADIUS
    return max([marker, *(r for ends, r in LIMB_RADIUS.items() if joint in ends)])

NAMES = list(CORE)
PARENT = list(CORE_PARENT)
REST = list(CORE_REST.copy())
GROUP = ["몸통"] * 17
for j in (1, 2, 3, 4, 5, 6):
    GROUP[j] = "다리"
for j in (11, 12, 13, 14, 15, 16):
    GROUP[j] = "팔"
for j in (9, 10):
    GROUP[j] = "머리"


def define(name, parent, neutral, group):
    NAMES.append(name)
    PARENT.append(parent)
    REST.append(np.asarray(neutral))
    GROUP.append(group)
    return len(NAMES) - 1


WAIST = define("허리", 0, [0, 0, 0.11], "몸통")
PARENT[7] = WAIST
STERNUM = define("명치", 7, [0, -0.02, 0.32], "몸통")
PARENT[8] = STERNUM
CLAV = [
    define(n + " 쇄골", 8, [s * 0.105, -0.01, 0.44], "몸통")
    for n, s in [("왼", 1), ("오른", -1)]
]
PARENT[11], PARENT[14] = CLAV
RIB = [
    define(n + " 갈비뼈 아래쪽", STERNUM, [s * 0.115, -0.025, 0.28], "몸통")
    for n, s in [("왼", 1), ("오른", -1)]
]
CHEST = define("가슴 앞 방향", 8, [0, -0.125, 0.43], "몸통")
PELVIS = define("골반 앞 방향", 0, [0, -0.115, 0], "몸통")
EARS = [
    define(n + " 귀", 10, [s * 0.077, 0, 0.68], "머리")
    for n, s in [("왼", 1), ("오른", -1)]
]
NOSE = define("코 방향", 10, [0, -0.115, 0.67], "머리")
PALMS = []
FEET = []
for side, sign, wrist, ankle in [("왼", 1, 13, 6), ("오른", -1, 16, 3)]:
    palm = define(
        side + " 손바닥 중심", wrist, REST[wrist] + [sign * 0.048, 0, -0.035], "손"
    )
    inner = define(
        side + " 손바닥 엄지 쪽",
        palm,
        REST[wrist] + [sign * 0.082, -0.032, -0.06],
        "손",
    )
    outer = define(
        side + " 손바닥 새끼 쪽", palm, REST[wrist] + [sign * 0.082, 0.032, -0.06], "손"
    )
    PALMS.append((palm, inner, outer))
    heel = define(side + " 뒤꿈치", ankle, REST[ankle] + [0, 0.065, -0.06], "발")
    ball = define(side + " 앞꿈치", ankle, REST[ankle] + [0, -0.115, -0.06], "발")
    big = define(
        side + " 안쪽 발끝", ball, REST[ankle] + [-sign * 0.043, -0.18, -0.055], "발"
    )
    small = define(
        side + " 바깥 발끝", ball, REST[ankle] + [sign * 0.043, -0.164, -0.055], "발"
    )
    FEET.append((heel, ball, big, small))
REST = np.array(REST)
# Sole landmarks already lie on the skin. Limb joints and the skull are centres.
SOLE_JOINTS = np.asarray(FEET).ravel()
FLOOR_JOINTS = sorted({0, 10, *np.asarray(list(LIMB_RADIUS)).ravel(),
                       *[hand[0] for hand in PALMS], *SOLE_JOINTS})
FLOOR_RADII = np.array([joint_surface_radius(j) for j in range(len(NAMES))])
FLOOR_RADII[SOLE_JOINTS] = 0.


def floor_penetration(clearance):
    """One-sided penalty, steeper once penetration exceeds the contact precision."""
    error = np.minimum(clearance, 0.) * 220.
    return error * np.hypot(1., error)


LINKS = [(p, j) for j, p in enumerate(PARENT) if p >= 0]
# The surface outlines make the rib cage, pelvis, palms and feet readable.
PALM_FACES = [(w, inside, outside) for w, (_, inside, outside) in zip((13, 16), PALMS)]
OUTLINES = [(1, PELVIS), (PELVIS, 4), (RIB[0], CHEST), (RIB[1], CHEST)]
for p, a, b in PALMS:
    OUTLINES.append((a, b))
for h, f, a, b in FEET:
    OUTLINES.extend([(h, a), (a, b), (b, h)])
