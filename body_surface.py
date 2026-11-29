"""A body-attached skin shared by contact fitting, the viewer and the editable rig."""

import numpy as np
import anatomy as A

# Each ring follows its local anatomical landmarks, including chest and pelvis facing.
# Rows describe height, width and depth: the radial facing landmark moves with the actor.
J = np.eye(len(A.NAMES))
hip = J[4] - J[1]
shoulder = J[11] - J[14]
belly = J[A.PELVIS] - J[0]
front = J[A.CHEST] - J[8]
RINGS = (
    (1.10 * J[0] - 0.10 * J[8], 0.69 * hip, 0.80 * belly),
    (0.77 * J[0] + 0.23 * J[8], 0.75 * hip, 0.98 * belly),
    (0.48 * J[0] + 0.52 * J[8], 0.40 * shoulder, 0.48 * belly + 0.52 * front),
    (0.17 * J[0] + 0.83 * J[8], 0.50 * shoulder, 1.04 * front),
    (0.92 * J[8] + 0.08 * J[9], 0.52 * shoulder, 0.86 * front),
    (0.25 * J[8] + 0.75 * J[9], 0.21 * shoulder, 0.57 * front),
    (0.65 * J[9] + 0.35 * J[10], 0.16 * shoulder, 0.55 * front),
)
SIDES = 12
ANGLES = np.arange(SIDES) * 2 * np.pi / SIDES
WEIGHTS = np.stack(
    [
        c + np.cos(t) * width + np.sin(t) * depth
        for c, width, depth in RINGS
        for t in ANGLES
    ]
)
FACES = [
    [
        i * SIDES + j,
        i * SIDES + (j + 1) % SIDES,
        (i + 1) * SIDES + (j + 1) % SIDES,
        (i + 1) * SIDES + j,
    ]
    for i in range(len(RINGS) - 1)
    for j in range(SIDES)
]
FACES += [
    list(reversed(range(SIDES))),
    list(range((len(RINGS) - 1) * SIDES, len(RINGS) * SIDES)),
]
CONTROLS = np.flatnonzero(np.any(WEIGHTS != 0, axis=0))
# Dense samples include the face interiors, avoiding bias toward ring edges.
SAMPLES = np.vstack((WEIGHTS, np.stack([WEIGHTS[face].mean(0) for face in FACES])))


TRIANGLES = np.array([(face[0], face[k], face[k + 1])
                      for face in FACES for k in range(1, len(face) - 1)])


def vertices(pose, samples=False):
    weights = SAMPLES if samples else WEIGHTS
    return weights[:, CONTROLS] @ pose[..., CONTROLS, :]


def pelvic_base(pose):
    """Bottom rim of the editable torso mesh, including pelvic tilt and yaw."""
    return WEIGHTS[:SIDES, CONTROLS] @ pose[..., CONTROLS, :]


def filled(pose):
    """Supply missing auxiliary facing points only for computing the anatomical envelope."""
    pose = pose.copy()
    side = pose[..., 11, :] - pose[..., 14, :]
    up = pose[..., 8, :] - pose[..., 0, :]
    forward = np.cross(side, up)
    forward /= np.maximum(1e-8, np.linalg.norm(forward, axis=-1, keepdims=True))
    for tip, joint, radius in [(A.CHEST, 8, 0.125), (A.PELVIS, 0, 0.115)]:
        pose[..., tip, :] = np.where(
            np.isfinite(pose[..., tip, :]).all(-1, keepdims=True),
            pose[..., tip, :],
            pose[..., joint, :] + radius * forward,
        )
    return pose
