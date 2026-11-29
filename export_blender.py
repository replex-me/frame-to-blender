"""Build an editable FK rig and a matching visible joint-and-bone model."""

import argparse
import os
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from scipy.spatial.transform import Rotation as Rot

import anatomy as A
import body_surface as B
from skeleton import COLORS


def linear_keys(action, path, axis, frames, values, constant=False):
    curve = action.fcurves.new(path, index=axis)
    points = curve.keyframe_points
    points.add(len(frames))
    xy = np.column_stack((frames, values)).astype(np.float32).ravel()
    points.foreach_set("co", xy)
    # Blender's enum values: CONSTANT = 0, LINEAR = 1.
    points.foreach_set(
        "interpolation", np.full(len(frames), 0 if constant else 1, np.int32)
    )
    curve.update()


def corners(values, epsilon):
    # Retain endpoints and every bend exceeding the interpolation error bound.
    if len(values) <= 2:
        return np.arange(len(values))
    keep = {0, len(values) - 1}
    todo = [(0, len(values) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        t = np.arange(1, b - a) / (b - a)
        pred = values[a] + t[:, None] * (values[b] - values[a])
        err = np.max(np.abs(values[a + 1 : b] - pred), axis=1)
        k = int(np.argmax(err))
        if err[k] > epsilon:
            m = a + k + 1
            keep.add(m)
            todo.extend([(a, m), (m, b)])
    return np.array(sorted(keep))


def quat_between(old, new):
    # Scalar-last shortest arc from rest direction to current bone direction.
    xyz = np.cross(np.broadcast_to(old, new.shape), new)
    w = 1 + np.clip(new @ old, -1.0, 1.0)
    q = np.column_stack((xyz, w))
    opposite = w < 1e-7
    if np.any(opposite):
        axis = np.eye(3)[np.argmin(np.abs(old))]
        axis = np.cross(axis, old)
        axis /= np.linalg.norm(axis)
        q[opposite] = np.r_[axis, 0]
    return Rot.from_quat(q)


def build_mesh(name, rig, color, skin=False):
    # Joints and rods are generated around these deforming vertices, so the
    # spheres stay round even when a bone changes length.
    mesh = bpy.data.meshes.new(name)
    edges = list(dict.fromkeys(tuple(sorted(e)) for e in A.LINKS + A.OUTLINES))
    vertices = A.REST.tolist()
    faces = []
    if skin:
        vertices.extend(B.vertices(A.REST).tolist())
        faces = [*A.PALM_FACES, *[[len(A.NAMES) + v for v in face] for face in B.FACES]]
    mesh.from_pydata(vertices, edges, faces)
    if skin:
        joint_scale = np.ones(len(vertices), dtype="f4")
        joint_scale[10] = A.HEAD_RADIUS / A.JOINT_RADIUS
        scale_attr = mesh.attributes.new("관절 표시 배율", "FLOAT", "POINT")
        scale_attr.data.foreach_set("value", joint_scale)
        palms = mesh.attributes.new("손바닥 면", "BOOLEAN", "FACE")
        palms.data.foreach_set("value", np.arange(len(faces)) < len(A.PALM_FACES))
        attribute = mesh.attributes.new("피부 표면", "BOOLEAN", "POINT")
        attribute.data.foreach_set(
            "value", np.r_[np.zeros(len(A.NAMES), bool), np.ones(len(B.WEIGHTS), bool)]
        )
        for j in B.CONTROLS:
            attribute = mesh.attributes.new(f"표면 가중치 {j}", "FLOAT", "POINT")
            attribute.data.foreach_set(
                "value", np.r_[np.zeros(len(A.NAMES)), B.WEIGHTS[:, j]].astype("f4")
            )
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for j, jname in enumerate(A.NAMES):
        obj.vertex_groups.new(name=jname).add([j], 1, "REPLACE")
    modifier = obj.modifiers.new("관절 뼈대", "ARMATURE")
    modifier.object = rig
    material = bpy.data.materials.new(name)
    rgb = [int(color[k : k + 2], 16) / 255 for k in (0, 2, 4)]
    material.diffuse_color = (*rgb, 1)
    obj.data.materials.append(material)
    mod = obj.modifiers.new("관절과 연결선", "NODES")
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    mod.node_group = tree
    for io in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )
    nodes, link = tree.nodes, tree.links.new
    geo = nodes.new("NodeGroupInput").outputs[0]
    out = nodes.new("NodeGroupOutput")
    surface = None
    palms = None
    if skin:
        # Sample the deformed joint positions before splitting the mesh. Using the
        # same affine skin as the solver keeps a pose edit attached to the body.
        original = geo
        palm_flag = nodes.new("GeometryNodeInputNamedAttribute")
        palm_flag.data_type = "BOOLEAN"
        palm_flag.inputs["Name"].default_value = "손바닥 면"
        isolate_palms = nodes.new("GeometryNodeSeparateGeometry")
        isolate_palms.domain = "FACE"
        link(original, isolate_palms.inputs["Geometry"])
        link(palm_flag.outputs["Attribute"], isolate_palms.inputs["Selection"])
        palms = isolate_palms.outputs["Selection"]
        select = nodes.new("GeometryNodeInputNamedAttribute")
        select.data_type = "BOOLEAN"
        select.inputs["Name"].default_value = "피부 표면"
        split = nodes.new("GeometryNodeSeparateGeometry")
        split.domain = "POINT"
        link(original, split.inputs["Geometry"])
        link(select.outputs["Attribute"], split.inputs["Selection"])
        geo = split.outputs["Inverted"]
        position = nodes.new("GeometryNodeInputPosition")
        total = None
        for j in B.CONTROLS:
            sample = nodes.new("GeometryNodeSampleIndex")
            sample.data_type = "FLOAT_VECTOR"
            sample.domain = "POINT"
            sample.inputs["Index"].default_value = int(j)
            link(original, sample.inputs["Geometry"])
            link(position.outputs[0], sample.inputs["Value"])
            weight = nodes.new("GeometryNodeInputNamedAttribute")
            weight.data_type = "FLOAT"
            weight.inputs["Name"].default_value = f"표면 가중치 {j}"
            scale = nodes.new("ShaderNodeVectorMath")
            scale.operation = "SCALE"
            link(sample.outputs["Value"], scale.inputs[0])
            link(weight.outputs["Attribute"], scale.inputs["Scale"])
            if total is None:
                total = scale.outputs[0]
            else:
                add = nodes.new("ShaderNodeVectorMath")
                add.operation = "ADD"
                link(total, add.inputs[0])
                link(scale.outputs[0], add.inputs[1])
                total = add.outputs[0]
        update = nodes.new("GeometryNodeSetPosition")
        link(split.outputs["Selection"], update.inputs["Geometry"])
        link(total, update.inputs["Position"])
        surface = update.outputs[0]
    curves = nodes.new("GeometryNodeMeshToCurve")
    link(geo, curves.inputs["Mesh"])
    circle = nodes.new("GeometryNodeCurvePrimitiveCircle")
    circle.inputs["Resolution"].default_value = 8
    circle.inputs["Radius"].default_value = 0.009
    sweep = nodes.new("GeometryNodeCurveToMesh")
    link(curves.outputs[0], sweep.inputs["Curve"])
    link(circle.outputs[0], sweep.inputs["Profile Curve"])
    sphere = nodes.new("GeometryNodeMeshIcoSphere")
    sphere.inputs["Radius"].default_value = A.JOINT_RADIUS
    sphere.inputs["Subdivisions"].default_value = 2
    instances = nodes.new("GeometryNodeInstanceOnPoints")
    link(geo, instances.inputs["Points"])
    link(sphere.outputs[0], instances.inputs["Instance"])
    if skin:
        radius = nodes.new("GeometryNodeInputNamedAttribute")
        radius.data_type = "FLOAT"
        radius.inputs["Name"].default_value = "관절 표시 배율"
        link(radius.outputs["Attribute"], instances.inputs["Scale"])
    realize = nodes.new("GeometryNodeRealizeInstances")
    link(instances.outputs[0], realize.inputs[0])
    join = nodes.new("GeometryNodeJoinGeometry")
    if surface is not None:
        link(surface, join.inputs[0])
        link(palms, join.inputs[0])
    link(sweep.outputs[0], join.inputs[0])
    link(realize.outputs[0], join.inputs[0])
    mat = nodes.new("GeometryNodeSetMaterial")
    link(join.outputs[0], mat.inputs[0])
    mat.inputs["Material"].default_value = material
    link(mat.outputs[0], out.inputs[0])
    return obj


def add_rig(slot, xyz, span, name=None, skin=False, frame_keys=False):
    active = span >= 0
    times = np.flatnonzero(active)
    title = f"무용수 {slot+1:02d}" + (" · " + name if name else "")
    arm = bpy.data.armatures.new(title)
    rig = bpy.data.objects.new(title + " · 뼈대", arm)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for j, name in enumerate(A.NAMES):
        bone = arm.edit_bones.new(name)
        bone.head = A.REST[A.PARENT[j]] if j else (0, 0, -0.055)
        bone.tail = A.REST[j]
    for j in range(1, len(A.NAMES)):
        child = arm.edit_bones[A.NAMES[j]]
        child.parent = arm.edit_bones[A.NAMES[A.PARENT[j]]]
        child.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.select_set(False)
    arm.display_type = "STICK"
    mats = []
    for j, name in enumerate(A.NAMES):
        bone = arm.bones[name]
        bone.inherit_scale = "NONE"
        group = arm.collections.get(A.GROUP[j]) or arm.collections.new(A.GROUP[j])
        group.assign(bone)
        mats.append(Rot.from_matrix(np.array(bone.matrix_local.to_3x3())))
    geo = build_mesh(title + " · 관절 모형", rig, COLORS[slot % len(COLORS)], skin)
    action = bpy.data.actions.new(title + " · 관절 동작")
    rig.animation_data_create().action = action
    data = xyz[times].astype(float)
    rest_vector = A.REST - A.REST[np.maximum(A.PARENT, 0)]
    # Collapse unavailable detail onto its parent's joint. This keeps an
    # occluded foot or palm from appearing as a rest-pose measurement.
    order = []

    def visit(j):
        if j in order:
            return
        if j:
            visit(A.PARENT[j])
        order.append(j)

    for j in range(len(A.NAMES)):
        visit(j)
    for j in order[1:]:
        invalid = ~np.isfinite(data[:, j]).all(1)
        data[invalid, j] = data[invalid, A.PARENT[j]]
    # Spans are independent across cuts and long gaps. Hold adjacent endpoints
    # instead of synthesising travel through an unobserved interval.
    boundaries = np.flatnonzero((np.diff(times) > 1) | (np.diff(span[times]) != 0)) + 1
    runs = np.split(np.arange(len(times)), boundaries)
    absolute = {0: mats[0]}
    loc = mats[0].inv().apply(data[:, 0] - A.REST[0])

    def key_indices(values, eps):
        if frame_keys:
            return np.arange(len(values))
        return np.concatenate([r[corners(values[r], eps)] for r in runs])

    def write_series(path, values, eps):
        keys = key_indices(values, eps)
        for i in range(values.shape[1]):
            linear_keys(action, path, i, times[keys] + 1, values[keys, i])

    write_series(rig.pose.bones[A.NAMES[0]].path_from_id("location"), loc, 0.0015)
    for j in order[1:]:
        parent = A.PARENT[j]
        v = data[:, j] - data[:, parent]
        length = np.linalg.norm(v, axis=1)
        good = length > 1e-5
        rest = rest_vector[j]
        unit = rest / np.linalg.norm(rest)
        direction = np.tile(unit, (len(length), 1))
        direction[good] = v[good] / length[good, None]
        absolute[j] = quat_between(unit, direction) * mats[j]
        basis = mats[j].inv() * mats[parent] * absolute[parent].inv() * absolute[j]
        coeff = basis.as_quat()[:, [3, 0, 1, 2]]
        # q and -q describe the same pose. Keep antipodes off interpolation paths.
        signs = np.where(np.sum(coeff[1:] * coeff[:-1], axis=1) < 0, -1, 1)
        coeff *= np.r_[1, np.cumprod(signs)][:, None]
        pb = rig.pose.bones[A.NAMES[j]]
        pb.rotation_mode = "QUATERNION"
        write_series(pb.path_from_id("rotation_quaternion"), coeff, 0.0018)
        sy = np.maximum(0.00001, length / np.linalg.norm(rest))[:, None]
        if np.max(abs(sy - 1)) > 0.0001:
            keys = key_indices(sy, 0.002)
            linear_keys(
                action, pb.path_from_id("scale"), 1, times[keys] + 1, sy[keys, 0]
            )
    changes = np.r_[0, np.flatnonzero(np.diff(active.astype(int))) + 1]
    for ob, act in [(rig, action), (geo, bpy.data.actions.new(title + " · 표시 구간"))]:
        ob.animation_data_create().action = act
        for field in ("hide_viewport", "hide_render"):
            linear_keys(
                act, field, 0, changes + 1, (~active[changes]).astype(float), True
            )
        # Legacy F-curves create the action slot on first insertion. Binding
        # the mesh before that leaves it visible even while its rig is hidden.
        ob.animation_data.action_slot = act.slots[0]
    return rig


def source_camera(scene, motion, out, video):
    camera = bpy.data.cameras.new("원본 시점")
    obj = bpy.data.objects.new("원본 시점", camera)
    scene.collection.objects.link(obj)
    scene.camera = obj
    width, height = map(int, motion["size"])
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    camera.sensor_fit = "HORIZONTAL"
    camera.sensor_width = 36
    obj.rotation_mode = "QUATERNION"
    # Blender looks down local -Z; the fitted camera looks along +Y.
    rotation = motion["camera_axes"] @ [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    quat = Rot.from_matrix(rotation).as_quat()[:, [3, 0, 1, 2]]
    flips = np.sum(quat[1:] * quat[:-1], axis=1) < 0
    quat *= np.r_[1, np.cumprod(np.where(flips, -1, 1))][:, None]
    for target, channels in [
        (obj, [("location", motion["camera_origin"]), ("rotation_quaternion", quat)]),
        (camera, [("lens", motion["focal"][:, None] * camera.sensor_width)]),
    ]:
        action = bpy.data.actions.new("원본 시점 · " + target.bl_rna.name)
        target.animation_data_create().action = action
        for name, values in channels:
            frames = np.arange(len(values)) + 1
            for axis in range(values.shape[1]):
                linear_keys(action, name, axis, frames, values[:, axis])
        target.animation_data.action_slot = action.slots[0]
    if video is not None:
        clip = bpy.data.movieclips.load(str(video.resolve()))
        clip.filepath = "//" + os.path.relpath(video.resolve(), out.resolve().parent)
        camera.show_background_images = True
        background = camera.background_images.new()
        background.source = "MOVIE_CLIP"
        background.clip = clip
        background.alpha = 0.75


def build(data, out, video=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    d = np.load(data)
    xyz = d["xyz"]
    span = d["span"]
    fps = float(d["fps"])
    scene = bpy.context.scene
    scene.render.fps = round(fps)
    scene.render.fps_base = round(fps) / fps
    scene.frame_start = 1
    scene.frame_end = len(xyz)
    for i in range(xyz.shape[1]):
        if np.any(span[:, i] >= 0):
            add_rig(
                i,
                xyz[:, i],
                span[:, i],
                str(d["actor_names"][i]) if "actor_names" in d else None,
                "surface_contacts" in d or "source_frame" in d,
                "direct_frame" in d and bool(np.all(d["direct_frame"])),
            )
    if "camera_axes" in d:
        source_camera(scene, d, out, video)
    active_frames = np.flatnonzero((span >= 0).any(axis=1))
    first = int(active_frames[0]) if len(active_frames) else 0
    scene.frame_set(1 + first)
    visible = span[first] >= 0
    if "focus" in d and d["focus"][first].any():
        visible = d["focus"][first]
    opening = xyz[first, visible].reshape(-1, 3)
    opening = opening[np.isfinite(opening).all(axis=1)]
    scene["표시 기준"] = (
        "손가락 제외 42개 관절 및 방향점. 가슴·골반 방향 및 쇄골·갈비뼈 위치는 몸통 기하로 추정. 가려진 세부점은 부모 관절 위치로 접힘."
    )
    if "source_frame" in d:
        scene["원본 시작 프레임"] = int(d["source_frame"][0])
        scene["표시 기준"] = (
            "손가락 제외 42개 관절 및 방향점. 보이는 점은 원본의 화면 위치에 맞췄고 "
            "옷 안의 관절, 가려진 관절과 깊이는 신체 치수 및 앞 장의 자세로 추정함."
        )
    scene["원본"] = str(d.get("source", ""))
    scene["시간"] = (
        "첫 장면은 1프레임. 촬영 시점 기준의 추정 위치이며 장면이 바뀌면 위치 기준도 달라짐."
    )
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.shading.color_type = "MATERIAL"
            space.overlay.show_overlays = False
            space.region_3d.view_rotation = Vector((-0.35, 0.92, -0.12)).to_track_quat(
                "-Z", "Y"
            )
            space.region_3d.view_distance = 4.3
            space.region_3d.view_location = (0, 0, 1.07)
            if len(opening):
                low, high = opening.min(axis=0), opening.max(axis=0)
                space.region_3d.view_location = (low + high) / 2
                space.region_3d.view_distance = max(
                    2.5, np.linalg.norm(high - low) * 1.4
                )
            space.region_3d.view_perspective = "ORTHO"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()), compress=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--video", type=Path)
    a = p.parse_args()
    build(a.data, a.output, a.video)
