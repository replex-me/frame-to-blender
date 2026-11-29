import numpy as np


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-7)


def solve_limb(pose, chain, target, children, bend=None):
    """Analytic two-bone IK, preserving observed bend plane and both segment lengths."""
    base, mid, tip = chain
    origin, elbow, wrist = pose[:, base], pose[:, mid], pose[:, tip]
    l1 = np.linalg.norm(elbow - origin, axis=-1)
    l2 = np.linalg.norm(wrist - elbow, axis=-1)
    ray = unit(target - origin)
    dist = np.clip(
        np.linalg.norm(target - origin, axis=-1), np.abs(l1 - l2) + 1e-6, l1 + l2 - 1e-6
    )
    along = (l1 * l1 - l2 * l2 + dist * dist) / (2 * np.maximum(dist, 1e-7))
    guide = elbow if bend is None else bend
    perp = guide - origin - ((guide - origin) * ray).sum(-1)[:, None] * ray
    # A straight limb has no unique bend plane. Use the least aligned basis axis.
    singular = np.linalg.norm(perp, axis=-1) < 1e-6
    perp[singular] = np.cross(
        ray[singular], np.eye(3)[np.argmin(np.abs(ray[singular]), axis=1)]
    )
    new_elbow = (
        origin
        + along[:, None] * ray
        + np.sqrt(np.maximum(0, l1 * l1 - along * along))[:, None] * unit(perp)
    )
    new_tip = origin + dist[:, None] * ray
    pose[:, children] += (new_tip - wrist)[:, None]
    pose[:, mid] = new_elbow
    pose[:, tip] = new_tip
