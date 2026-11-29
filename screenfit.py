"""Use source-space constraints to retain measured extremities after temporal reconciliation."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
import anatomy as A
from limb_fit import solve_limb
from trajectories import reconcile, enforce_contacts
from direct_frame_pose import nearest_contact_patch


def project(data, xyz):
    local = np.einsum(
        "fajk,fkl->fajl",
        xyz - data["camera_origin"][:, None, None],
        data["camera_axes"],
    )
    xy = local[..., [0, 2]] / np.maximum(local[..., 1, None], 0.05)
    scale = data["focal"] * data["size"][0]
    return xy * [1, -1] * scale[:, None, None, None] + data["size"] / 2, local[
        ..., 1
    ] / scale[:, None, None]


def refine_pixels(data, pages):
    stable = reconcile(data, pages)
    body = stable["xyz"].astype(float)
    xy, meters_per_pixel = project(data, body)
    target = np.zeros_like(xy)
    weights = np.zeros(xy.shape[:-1])
    for i, page in enumerate(pages):
        if page.get("interpolated"):
            continue
        for who, marks in page["actors"].items():
            a = int(who)
            auto = set(page.get("machine_proposals", {}).get(who, []))
            interpolated = set(page.get("interpolated_landmarks", {}).get(who, []))
            tracked = set(page.get("tracked_and_reviewed", {}).get(who, []))
            for k, (x, y, status) in marks.items():
                j = int(k)
                if j in auto or j in interpolated:
                    continue
                target[i, a, j] = [x, y] - xy[i, a, j]
                weights[i, a, j] = (
                    0.5 if j in tracked else 1 if status == "contour" else 2
                )
    lengths = np.linalg.norm(target, axis=-1)
    weights[~np.isfinite(lengths)] = 0
    target = np.nan_to_num(target)
    # Spread a measured offset over nearby frames in the same shot. Screen motion is
    # already in the trajectory; only the residual is blended with adjacent evidence.
    out = body.copy()
    ranges = np.r_[data["cuts"], len(body)]
    chains = [
        ((11, 12, 13), A.PALMS[0]),
        ((14, 15, 16), A.PALMS[1]),
        ((4, 5, 6), A.FEET[0]),
        ((1, 2, 3), A.FEET[1]),
    ]
    for a in range(out.shape[1]):
        for begin, end in zip(ranges, ranges[1:]):
            active = np.isfinite(body[begin:end, a, 0, 0])
            boundaries = np.flatnonzero(np.diff(np.r_[False, active, False]))
            for lo, hi in boundaries.reshape(-1, 2) + begin:
                g = out[lo:hi, a]
                w = weights[lo:hi, a]
                sigma = max(1.0, float(data["fps"]) * 0.09)
                conf = gaussian_filter1d(w, sigma, axis=0, mode="nearest")
                delta = gaussian_filter1d(
                    target[lo:hi, a] * w[..., None], sigma, axis=0, mode="nearest"
                ) / (0.035 + conf[..., None])
                screen = delta * meters_per_pixel[lo:hi, a, :, None]
                basis = data["camera_axes"][lo:hi]
                delta3 = (
                    screen[..., 0, None] * basis[:, None, :, 0]
                    - screen[..., 1, None] * basis[:, None, :, 2]
                )
                torso = [0, 1, 4, 8, 9, 11, 14]
                root = (delta3[:, torso] * conf[:, torso, None]).sum(axis=1) / (
                    0.3 + conf[:, torso].sum(axis=1, keepdims=True)
                )
                g += root[:, None]
                for chain, ends in chains:
                    mid, tip = chain[1:]
                    hand = [tip, *ends]
                    confidence = conf[:, hand]
                    step = (delta3[:, hand] * confidence[..., None]).sum(axis=1) / (
                        0.035 + confidence.sum(axis=1, keepdims=True)
                    )
                    active = np.clip(confidence.sum(axis=1, keepdims=True) / 0.15, 0, 1)
                    dest = g[:, tip] + active * (step - root)
                    bend = g[:, mid] + np.clip(conf[:, mid, None] / 0.15, 0, 1) * (
                        delta3[:, mid] - root
                    )
                    solve_limb(g, chain, dest, list(ends), bend=bend)
    enforce_contacts(out, body, pages)
    for i, page in enumerate(pages):
        for link in page.get("links", []):
            if "surface" in link:
                (a, j), (b, region) = link["surface"]
                regions = [region]
            elif "inferred_surface" in link:
                (a, j), (b, regions) = link["inferred_surface"]
            else:
                continue
            if not np.isfinite(out[i, [a, b], 0]).all():
                continue
            side = next((n for n, hand in enumerate(A.PALMS) if j in hand), None)
            if side is None:
                continue
            chain = ((11, 12, 13), (14, 15, 16))[side]
            wrist = chain[-1]
            end = A.PALMS[side]
            site = nearest_contact_patch(body[i, b], body[i, a, j], regions)
            target = out[i, a, wrist] + site @ out[i, b] - out[i, a, j]
            solve_limb(out[i : i + 1, a], chain, target[None], list(end))
    pix, _ = project(data, out)
    return dict(data, xyz=out.astype("f4"), projected_px=pix.astype("f4"))
