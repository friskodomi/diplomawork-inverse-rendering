"""Photographs of downloaded GLB / glTF models, as input for the inverse-rendering pipeline.

Each object is scaled to a common size, stood on a floor at the world origin and photographed from a ring of
camera positions under fixed, simple light: a uniform ambient world plus one (or two) weak spotlights.
The object's own materials and textures are kept.

Command line (renders and exits; the model paths can also be given after "--"):
    blender -b -P blender_render_photos.py
    blender -b -P blender_render_photos.py -- C:/models/chair.glb C:/models/lamp.glb

Output: OUTPUT_DIR/<object name>/view_000.png, view_001.png, ... One folder per object, which can be used
directly as INPUT_DIR of the pipeline notebook.
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------
# One path or a list. An entry can also be a dict with per-object overrides:
#   {"path": "C:/models/chair.glb", "yaw": 90}
OBJECTS = []  # Pass model paths after -- or populate this list.
OUTPUT_DIR = os.path.join("..", ".data", "local", "_INPUT_RENDERS")  # relative to this script

OBJECT_YAW = 0             # degrees about Z, applied after import; turns the object's front

# Downloads come in arbitrary units, so every object is scaled to this size in Blender units.
OBJECT_SIZE = 1.0
SIZE_REFERENCE = "largest"  # "largest" bounding-box side, or "height" (Z extent after import)
FORCE_SMOOTH = False       # True smooths every face; leave off to keep the file's own normals

MATERIAL_ROUGHNESS = None  # None keeps each material's value; a number overrides it (unless a texture drives it)
MATERIAL_METALLIC = 0.0    # inverse rendering assumes mostly diffuse surfaces; None keeps the file's value
REMOVE_SPECULAR = True     # zeroes specular, coat and sheen so there are no highlights (purely diffuse look)
FALLBACK_COLOR = (0.7, 0.7, 0.7)  # used when the model has no material at all

ENGINE = "CYCLES"          # "CYCLES" (accurate light and shadow) or "EEVEE" (fast)
SAMPLES = 128
RESOLUTION = (1024, 1024)
USE_GPU = True             # falls back to the CPU when no GPU is found
VIEW_TRANSFORM = "Standard"  # "Standard" keeps colours and shading linear in appearance; "AgX" / "Filmic" roll off highlights
EXPOSURE = 0.0

# Ambient light: a uniform world. Its colour times strength is also the backdrop brightness.
AMBIENT_COLOR = (0.9, 0.9, 0.9)
AMBIENT_STRENGTH = 1.0     # lower ambient = darker shadows (more contrast with the spotlight)
FLOOR = False              # True adds a matte floor with a shadow, but then no view can come from below (negative elevation)
FLOOR_COLOR = (0.6, 0.6, 0.6)

# Spotlights, fixed in the world while the camera moves around the object (like a real room).
# "strength" is the brightness of a white surface facing the light, in image units where 1.0 is white;
# 0.5 is a weak key light that adds half of a white surface's brightness on top of the ambient light.
# "azimuth" 0 = from the front (-Y), positive turns towards +X. "size" is the light's radius in object radii
# (larger = softer shadow). "cover" is how many object radii around the object the light cone lights up.
# Add a second dict for a weak fill light, e.g. {"azimuth": 60, "elevation": 30, "strength": 0.2, "size": 1.0}.
SPOTLIGHTS = [
    {"azimuth": -40, "elevation": 50, "strength": 0.6, "size": 0.02, "cover": 1.5, "blend": 0.4},  # small size = hard shadow edge
]
LIGHT_DISTANCE = 4.5       # in object radii
LIGHT_FOLLOWS_CAMERA = False  # True makes each light's azimuth relative to the camera, like a flash

# Camera positions: (elevation in degrees above the horizon, number of views). Several rings can be listed;
# every second ring is shifted by half a step so the views interleave. Many VGGT views need overlap, so keep
# neighbouring views at most about 45 degrees apart.
LENS_MM = 50
VIEW_RINGS = [(15, 8), (-20, 6), (55, 4), (-60, 4)]
AZIMUTH_START = 0          # azimuth of the first view; 0 = front (-Y)
FRAME_FILL = 0.8           # the object fills at most this fraction of the frame along its tightest axis

if os.environ.get("CAPTURE_SETTINGS"):
    with open(os.environ["CAPTURE_SETTINGS"], encoding="utf-8") as _file:
        globals().update(json.load(_file))

if "--" in sys.argv and len(sys.argv) > sys.argv.index("--") + 1:
    OBJECTS = sys.argv[sys.argv.index("--") + 1:]
if isinstance(OBJECTS, (str, dict)):
    OBJECTS = [OBJECTS]


# --------------------------------------------------------------------------------------
# Object
# --------------------------------------------------------------------------------------
def clear_scene():
    for collection in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                       bpy.data.cameras, bpy.data.worlds, bpy.data.images):
        for item in list(collection):
            collection.remove(item)


def import_model(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    if os.path.splitext(path)[1].lower() not in (".glb", ".gltf"):
        raise ValueError(f"Only .glb and .gltf files are supported: {path}")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)  # glTF is Y-up; the importer converts it to Blender's Z-up
    return [o for o in bpy.data.objects if o not in before]


def single_mesh(imported):
    """Flatten the import into one mesh object with all transforms baked in and the materials kept."""
    meshes = [o for o in imported if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("The file contains no mesh object.")
    # glTF nests meshes under empty nodes; unparent first so the node transforms stay in the world matrix.
    for obj in meshes:
        world = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = world
    for obj in imported:
        if obj.type != "MESH":
            bpy.data.objects.remove(obj)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    # A mesh instanced by several nodes is shared data, which cannot be transformed in place.
    bpy.ops.object.make_single_user(object=True, obdata=True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def vertex_positions(obj):
    flat = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", flat)
    return flat.reshape(-1, 3)


def place_on_floor(obj, yaw):
    """Rotate by yaw, scale to OBJECT_SIZE, centre in XY and put the lowest point on Z = 0."""
    if yaw:
        obj.data.transform(Matrix.Rotation(math.radians(yaw), 4, "Z"))
    points = vertex_positions(obj)
    low, high = points.min(axis=0), points.max(axis=0)
    size = high - low
    reference = size[2] if SIZE_REFERENCE == "height" else size.max()
    if reference <= 0:
        raise RuntimeError("The object has no extent.")
    scale = OBJECT_SIZE / reference
    offset = Vector((-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]))
    obj.data.transform(Matrix.Scale(scale, 4) @ Matrix.Translation(offset))
    obj.data.update()
    return scale


def adjust_materials(obj):
    if not any(obj.data.materials):
        mat = bpy.data.materials.new("FallbackMaterial")
        mat.use_nodes = True
        shader = mat.node_tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = (*FALLBACK_COLOR, 1.0)
        shader.inputs["Roughness"].default_value = 0.6
        if REMOVE_SPECULAR:
            shader.inputs["Specular IOR Level"].default_value = 0.0
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        print("The model has no material; using the fallback colour.")
        return
    for mat in obj.data.materials:
        if mat is None or not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type != "BSDF_PRINCIPLED":
                continue
            for name, value in (("Roughness", MATERIAL_ROUGHNESS), ("Metallic", MATERIAL_METALLIC)):
                if value is not None and not node.inputs[name].is_linked:
                    node.inputs[name].default_value = value
            if REMOVE_SPECULAR:
                for name in ("Specular IOR Level", "Coat Weight", "Sheen Weight"):
                    socket = node.inputs.get(name)
                    if socket is None:
                        continue
                    for link in list(socket.links):
                        mat.node_tree.links.remove(link)
                    socket.default_value = 0.0


# --------------------------------------------------------------------------------------
# Scene, lights, camera
# --------------------------------------------------------------------------------------
def direction(azimuth, elevation):
    az, el = math.radians(azimuth), math.radians(elevation)
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))


def use_gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        if [d for d in prefs.devices if d.type != "CPU"]:
            for device in prefs.devices:
                device.use = device.type != "CPU"
            scene.cycles.device = "GPU"
            return kind
    return None


def configure_render(scene):
    render = scene.render
    render.resolution_x, render.resolution_y = RESOLUTION
    render.resolution_percentage = 100
    render.film_transparent = False
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    try:
        scene.view_settings.view_transform = VIEW_TRANSFORM
    except TypeError:
        print(f"View transform {VIEW_TRANSFORM!r} is not available; keeping the default.")
    scene.view_settings.exposure = EXPOSURE
    if ENGINE.upper() == "CYCLES":
        render.engine = "CYCLES"
        scene.cycles.samples = SAMPLES
        scene.cycles.use_denoising = True
        print("Cycles device:", (use_gpu(scene) if USE_GPU else None) or "CPU")
    else:
        for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                render.engine = name
                break
            except TypeError:
                continue
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = SAMPLES


def build_world(scene):
    world = bpy.data.worlds.new("Ambient")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (*AMBIENT_COLOR, 1.0)
    background.inputs["Strength"].default_value = AMBIENT_STRENGTH
    scene.world = world


def add_floor(scene, radius):
    half = radius * 400
    mesh = bpy.data.meshes.new("Floor")
    mesh.from_pydata([(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)], [], [(0, 1, 2, 3)])
    floor = bpy.data.objects.new("Floor", mesh)
    floor.location = (0.0, 0.0, -0.0005 * OBJECT_SIZE)  # just below the object so the contact is not z-fighting
    scene.collection.objects.link(floor)
    mat = bpy.data.materials.new("Floor")
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*FLOOR_COLOR, 1.0)
    shader.inputs["Roughness"].default_value = 1.0
    mesh.materials.append(mat)


def look_rotation(from_point, to_point):
    return (to_point - from_point).to_track_quat("-Z", "Y")


def set_spotlights(scene, lights, focus, radius, camera_azimuth):
    for light in lights:
        bpy.data.objects.remove(light)
    lights.clear()
    distance = LIGHT_DISTANCE * radius
    for k, spec in enumerate(SPOTLIGHTS):
        data = bpy.data.lights.new(f"Spot{k}", "SPOT")
        # A point or spot light of P watts gives a white surface facing it, at distance d, the value P / (4 pi^2 d^2).
        data.energy = spec["strength"] * 4 * math.pi ** 2 * distance ** 2
        data.color = spec.get("color", (1.0, 1.0, 1.0))
        data.shadow_soft_size = spec.get("size", 0.5) * radius
        half_angle = math.asin(min(0.99, spec.get("cover", 2.5) * radius / distance))
        data.spot_size = min(math.radians(170), 2 * half_angle)
        data.spot_blend = spec.get("blend", 0.4)
        light = bpy.data.objects.new(f"Spot{k}", data)
        azimuth = spec["azimuth"] + (camera_azimuth if LIGHT_FOLLOWS_CAMERA else 0)
        light.location = focus + direction(azimuth, spec["elevation"]) * distance
        light.rotation_euler = look_rotation(light.location, focus).to_euler()
        scene.collection.objects.link(light)
        lights.append(light)


def view_list():
    views = []
    for ring, (elevation, count) in enumerate(VIEW_RINGS):
        shift = 180.0 / count if ring % 2 else 0.0
        views += [(AZIMUTH_START + shift + 360.0 * i / count, elevation) for i in range(count)]
    return views


def fit_distance(points, focus, views, sensor_width):
    """One camera distance at which the object stays within FRAME_FILL of the frame from every view."""
    width, height = RESOLUTION
    tan_long = (sensor_width / 2) / LENS_MM
    tan_x = tan_long * (1.0 if width >= height else width / height)
    tan_y = tan_long * (1.0 if height >= width else height / width)
    relative = points - np.array(focus)
    distance = 0.0
    for azimuth, elevation in views:
        towards_camera = direction(azimuth, elevation)
        rotation = look_rotation(towards_camera, Vector((0, 0, 0)))
        right = np.array(rotation @ Vector((1, 0, 0)))
        up = np.array(rotation @ Vector((0, 1, 0)))
        along = relative @ np.array(towards_camera)
        # A point at lateral offset x and depth (d - along) must satisfy x <= FRAME_FILL * tan * depth.
        need = along + np.maximum(np.abs(relative @ right) / tan_x, np.abs(relative @ up) / tan_y) / FRAME_FILL
        distance = max(distance, float(need.max()))
    return distance


# --------------------------------------------------------------------------------------
# Per object
# --------------------------------------------------------------------------------------
def photograph(entry, output_root):
    spec = {"path": entry} if isinstance(entry, (str, os.PathLike)) else dict(entry)
    path = os.fspath(spec["path"])
    name = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.join(output_root, name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n=== {name} ===")

    clear_scene()
    scene = bpy.context.scene
    configure_render(scene)
    build_world(scene)

    obj = single_mesh(import_model(path))
    scale = place_on_floor(obj, spec.get("yaw", OBJECT_YAW))
    if FORCE_SMOOTH:
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    adjust_materials(obj)

    points = vertex_positions(obj)
    low, high = points.min(axis=0), points.max(axis=0)
    focus = Vector((low + high) / 2)
    radius = float(np.linalg.norm(high - low) / 2)
    print(f"Scaled by {scale:.6g}; size {tuple(round(float(v), 3) for v in high - low)}, "
          f"{len(obj.data.vertices)} vertices, {len(obj.data.polygons)} faces")

    if FLOOR:
        add_floor(scene, radius)

    data = bpy.data.cameras.new("Camera")
    data.lens = LENS_MM
    camera = bpy.data.objects.new("Camera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera

    views = view_list()
    distance = fit_distance(points, focus, views, data.sensor_width)
    data.clip_start = distance * 0.01
    data.clip_end = distance * 1000
    print(f"Camera distance {distance:.3f} for {len(views)} views")

    lights = []
    for index, (azimuth, elevation) in enumerate(views):
        camera.location = focus + direction(azimuth, elevation) * distance
        camera.rotation_euler = look_rotation(camera.location, focus).to_euler()
        if index == 0 or LIGHT_FOLLOWS_CAMERA:
            set_spotlights(scene, lights, focus, radius, azimuth)
        scene.render.filepath = os.path.join(out_dir, f"view_{index:03d}.png")
        bpy.ops.render.render(write_still=True)
        print("Rendered", scene.render.filepath)
    return out_dir


def main():
    if not OBJECTS:
        raise ValueError("Pass one or more model paths after --, or set OBJECTS.")
    here = os.path.dirname(os.path.abspath(globals().get("__file__", "") or "."))
    output_root = os.path.join(here, OUTPUT_DIR or "synthetic_photos")  # relative paths are taken from the script folder
    folders = [photograph(entry, output_root) for entry in OBJECTS]
    print("\nPhotographs written to:")
    for folder in folders:
        print("  ", folder)


main()
