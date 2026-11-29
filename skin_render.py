"""Draw the body surface and joint rig with a per-pixel depth buffer."""

import numpy as np

import anatomy as A
import body_surface as B
from skeleton import COLORS

PALETTE = [np.array(tuple(bytes.fromhex(color)[::-1])) for color in COLORS]
YAW, PITCH = np.deg2rad([27, 9])
RIGHT = np.array([np.cos(YAW), np.sin(YAW), 0.0])
DEPTH = np.array([-np.sin(YAW) * np.cos(PITCH), np.cos(YAW) * np.cos(PITCH), -np.sin(PITCH)])
DOWN = -np.cross(RIGHT, DEPTH)
BASIS = np.stack([RIGHT, DOWN, DEPTH], axis=1)
FACES = np.array(B.FACES[:-2])


class DepthBuffer:
    """Rasterize in camera space. Smaller depths are closer in both camera modes."""

    def __init__(self, view, center, scale, focal=None):
        self.view = view
        self.height, self.width = view.shape[:2]
        self.depth = np.full((self.height, self.width), np.inf, dtype=np.float32)
        self.center, self.scale, self.focal = center, scale, focal
        self.x = np.arange(self.width, dtype=np.float32)
        self.y = np.arange(self.height, dtype=np.float32)

    def project(self, xyz):
        if self.focal is None:
            uv = (xyz[..., :2] - self.center) * self.scale
        else:
            uv = xyz[..., :2] * self.focal / np.maximum(xyz[..., 2:3], 0.05)
        return uv + [self.width / 2, self.height / 2]

    def bounds(self, xy, padding=0):
        x, y = np.maximum(0, np.floor(xy.min(axis=0) - padding)).astype(int)
        u, v = np.minimum([self.width, self.height], np.ceil(xy.max(axis=0) + padding) + 1).astype(int)
        if x >= u or y >= v:
            return None
        return np.s_[y:v, x:u], self.x[None, x:u], self.y[y:v, None]

    def paint(self, region, depth, covered, color):
        current = self.depth[region]
        near = covered & (depth < current)
        np.copyto(current, depth, where=near, casting='unsafe')
        self.view[region][near] = color

    def triangle(self, xy, z, color):
        box = self.bounds(xy)
        if box is None:
            return
        uv, p, q = xy[0], xy[1] - xy[0], xy[2] - xy[0]
        det = p[0] * q[1] - p[1] * q[0]
        if abs(det) < 1e-8:
            return
        region, x, y = box
        dx, dy = x - uv[0], y - uv[1]
        a = (q[1] * dx - q[0] * dy) / det
        b = (p[0] * dy - p[1] * dx) / det
        c = 1 - a - b
        inside = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6)
        if self.focal is None:
            depth = c * z[0] + a * z[1] + b * z[2]
        else:
            depth = 1 / np.maximum(1e-12, c / z[0] + a / z[1] + b / z[2])
        self.paint(region, depth, inside, color)

    def stroke(self, xy, z, radius, color):
        # The rounded cross-section puts the visible surface in front of its axis.
        scales = self.scale if self.focal is None else self.focal / z
        box = self.bounds(xy, max(1., radius * np.max(scales)) + 1)
        if box is None:
            return
        region, x, y = box
        delta = xy[-1] - xy[0]
        dx, dy = x - xy[0, 0], y - xy[0, 1]
        t = np.clip((delta[0] * dx + delta[1] * dy) / max(1e-9, delta @ delta), 0, 1)
        distance2 = (dx - t * delta[0]) ** 2 + (dy - t * delta[1]) ** 2
        if self.focal is None:
            center_depth = (1 - t) * z[0] + t * z[-1]
            scale = self.scale
        else:
            center_depth = 1 / ((1 - t) / z[0] + t / z[-1])
            scale = self.focal / center_depth
        screen_r2 = np.maximum(.65, radius * scale) ** 2
        depth = center_depth - radius * np.sqrt(np.maximum(0, 1 - distance2 / screen_r2))
        self.paint(region, depth, distance2 <= screen_r2, color)


def draw(view, pose, center, scale, focus=None, camera=None):
    if camera is None:
        origin, basis, focal = np.zeros(3), BASIS, None
    else:
        origin, axes, focal = camera
        basis = np.column_stack((axes[:, 0], -axes[:, 2], axes[:, 1]))
    raster = DepthBuffer(view, center, scale, focal)
    for who in np.flatnonzero(np.isfinite(pose[:, 0, 0])):
        if focus is not None and not focus[who]:
            continue
        body = B.filled(pose[who])
        points = (body - origin) @ basis
        valid = np.isfinite(points).all(1)
        if focal is not None:
            valid &= points[:, 2] > .05
        xy = raster.project(points)
        rgb = PALETTE[who % len(PALETTE)]
        bone = (0.79 * rgb + 12).astype(np.uint8)
        surf = (B.vertices(body) - origin) @ basis
        if np.isfinite(surf).all() and (focal is None or np.all(surf[:, 2] > .05)):
            uv = raster.project(surf)
            faces = surf[FACES]
            normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
            shade = np.abs(normals[:, 2]) / np.maximum(1e-9, np.linalg.norm(normals, axis=1))
            for i, face in enumerate(B.FACES):
                color = (rgb * (.39 + .27 * shade[i]) + 12).astype(np.uint8) if i < len(FACES) else bone
                for k in range(1, len(face) - 1):
                    tri = [face[0], face[k], face[k + 1]]
                    raster.triangle(uv[tri], surf[tri, 2], color)
        for face in A.PALM_FACES:
            ids = list(face)
            if valid[ids].all():
                raster.triangle(xy[ids], points[ids, 2], rgb)
        for a, b in A.LINKS + A.OUTLINES:
            if valid[a] and valid[b]:
                ids = [a, b]
                raster.stroke(xy[ids], points[ids, 2], A.LIMB_RADIUS.get((a, b), .010), bone)
        for j in np.flatnonzero(valid):
            radius = A.HEAD_RADIUS if j == 10 else A.JOINT_RADIUS
            raster.stroke(xy[j:j + 1], points[j:j + 1, 2], radius, rgb)
