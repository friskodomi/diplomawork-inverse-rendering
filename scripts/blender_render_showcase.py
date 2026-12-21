"""Showcase renders of one object alone in an empty Blender scene: object, camera and lights.

Command line (renders and exits; the object path can also be given after "--"):
    blender -b -P blender_render_showcase.py
    blender -b -P blender_render_showcase.py -- C:/path/to/object.ply

Inside Blender (Scripting tab > Run Script) this clears the open scene and renders from it.

Three sets of images show how the object reacts to light:
    turntable_*  the object seen from several sides under one soft shadow-casting key light
    light_*      the same view under different lighting setups
    sweep_*      one key light circling the object
"""
import math
import os
import sys
from contextlib import nullcontext

import bpy
from mathutils import Matrix, Vector

# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------
OBJECT_PATH = ""  # Set in SHOWCASE_SETTINGS or pass a mesh path after --.
OUTPUT_DIR = ""            # empty = a "showcase" folder next to the object file
KEEP_SOURCE_MATERIALS = False  # Preserve imported mesh materials for source comparisons.

# The object is moved so its bounding-box centre sits on the world origin, with Z up.
# "center": box centre at the origin.  "base": box bottom-centre at the origin.
ORIGIN_MODE = "center"
OBJECT_HEIGHT = 1.0        # Blender units; 0 keeps the imported size
OBJECT_YAW = 180           # degrees about Z; turns the front of the object towards the camera (azimuth 0)

ENGINE = "CYCLES"          # "CYCLES" (accurate light and shadow) or "EEVEE" (fast)
SAMPLES = 128
RESOLUTION = (1280, 1280)
USE_GPU = True             # falls back to the CPU when no GPU is found
VIEW_TRANSFORM = "Standard"  # "Standard" keeps the object's colours; "AgX" / "Filmic" roll off highlights
EXPOSURE = 0.0

BACKGROUND = (0.28, 0.28, 0.30)   # backdrop colour; it is also the ambient light the object receives
WORLD_STRENGTH = 0.7       # ambient strength; raise for flatter, softer light
TRANSPARENT = False        # True writes RGBA PNGs with an empty background
FLOOR = True               # an invisible floor under the object that only shows the key light's shadow

MATERIAL_ROUGHNESS = 0.55  # lower = shinier, with sharper highlights
MATERIAL_SPECULAR = 0.5
POINT_RADIUS = 0.008       # sphere size for point clouds (files with no faces), as a fraction of the object height

# Smooths scan noise and the voxel ripples of the surface; the file itself is not modified.
# More iterations = smoother, but thin parts (the stems) slowly shrink: 30 is a good balance.
# Closes the small holes the scan leaves in the mesh; larger openings (the vase mouth, the edge of the
# base plate) have more edges than this and stay open. 0 turns it off.
FILL_HOLE_EDGES = 2000
# Openings whose outline touches itself (under the wings) are skipped by the fill above; these are filled
# separately up to this many vertices. Keep it below the size of the vase mouth and the base-plate edge.
FILL_TOUCHING_HOLE_VERTS = 600
SMOOTH_MESH = True
SMOOTH_ITERATIONS = 30
SMOOTH_FACTOR = 0.5
# Point clouds have no faces, so each point is instead pulled towards the average of its nearest points.
SMOOTH_POINTS = True
SMOOTH_POINT_NEIGHBOURS = 24
SMOOTH_POINT_ITERATIONS = 30
# A points file is rendered from the mesh it came from instead: the mesh is hole-filled and smoothed as above,
# then as many points as the file has are sampled from its surface, so the points have no gaps or pits.
POINTS_FROM_MESH = True
POINTS_DENSITY = 3.0       # times the file's point count; the spheres shrink to match, so detail gets finer and smoother
POINTS_MESH_PATH = ""      # empty = the points file's name with "points" / "point" changed to "mesh"
LENS_MM = 50
CAMERA_ELEVATION = 15      # degrees above the horizon
HERO_AZIMUTH = 35          # camera azimuth for the lighting images; 0 = front (-Y), positive turns towards +X

RENDER_TURNTABLE = True
TURNTABLE_ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]
TURNTABLE_LIGHTS = "soft_key"  # a key from LIGHT_PRESETS below
RENDER_LIGHT_PRESETS = True
RENDER_LIGHT_SWEEP = True
SWEEP_STEPS = 8

LIGHT_GAIN = 0.18          # multiplies every light's power; raise it for a brighter image
LIGHT_DISTANCE = 4.5       # in object radii; farther lights fall off more evenly
FRAME_MARGIN = 1.05        # camera distance relative to the tightest fit of the bounding sphere

# Light azimuth is relative to the camera (0 = from the camera, 180 = from behind the object).
# "power" is in watts for a light 3 m away; it is scaled with distance so exposure stays constant.
# "size" is the light's width in object radii; larger lights give softer shadows.
# The ambient light from BACKGROUND / WORLD_STRENGTH is always present on top of these.
LIGHT_PRESETS = {
    "ambient_only": [],
    "soft_key": [
        {"azimuth": -35, "elevation": 45, "power": 450, "size": 3.0},
    ],
    "three_point": [
        {"azimuth": -40, "elevation": 35, "power": 500, "size": 2.5},                     # key
        {"azimuth": 55, "elevation": 10, "power": 150, "size": 3.5},                      # fill
        {"azimuth": 160, "elevation": 30, "power": 300, "size": 2.0},                     # rim
    ],
    "side_light": [
        {"azimuth": -90, "elevation": 20, "power": 700, "size": 3.0},
    ],
    "top_down": [
        {"azimuth": 0, "elevation": 85, "power": 700, "size": 3.0},
    ],
    "warm_cool": [
        {"azimuth": -50, "elevation": 30, "power": 500, "size": 2.5, "color": (1.0, 0.72, 0.45)},
        {"azimuth": 150, "elevation": 25, "power": 450, "size": 2.5, "color": (0.45, 0.65, 1.0)},
    ],
}
SWEEP_KEY = {"elevation": 35, "power": 450, "size": 3.0}

# The pipeline notebook passes its settings as a JSON file; each key replaces the constant of the same name.
if os.environ.get("SHOWCASE_SETTINGS"):
    import json
    with open(os.environ["SHOWCASE_SETTINGS"], encoding="utf-8") as _file:
        globals().update(json.load(_file))

if "--" in sys.argv and len(sys.argv) > sys.argv.index("--") + 1:
    OBJECT_PATH = sys.argv[sys.argv.index("--") + 1]


# --------------------------------------------------------------------------------------
# Object
# --------------------------------------------------------------------------------------
def clear_scene():
    """Remove everything from the open file; unlike a factory reset this is safe from the Scripting tab."""
    for collection in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                       bpy.data.cameras, bpy.data.worlds, bpy.data.images):
        for item in list(collection):
            collection.remove(item)


def viewport_context():
    """Importers and object operators only poll true with a 3D viewport in context."""
    window = bpy.context.window
    if window is not None:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                region = next(r for r in area.regions if r.type == "WINDOW")
                return bpy.context.temp_override(window=window, area=area, region=region)
    return nullcontext()


def import_object(path):
    """Import any supported file and return the objects it created."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    before = set(bpy.data.objects)
    ext = os.path.splitext(path)[1].lower()
    ops = bpy.ops
    if ext in (".glb", ".gltf"):
        ops.import_scene.gltf(filepath=path)
    elif ext == ".ply":
        (ops.wm.ply_import if hasattr(ops.wm, "ply_import") else ops.import_mesh.ply)(filepath=path)
    elif ext == ".obj":
        (ops.wm.obj_import if hasattr(ops.wm, "obj_import") else ops.import_scene.obj)(filepath=path)
    elif ext == ".stl":
        (ops.wm.stl_import if hasattr(ops.wm, "stl_import") else ops.import_mesh.stl)(filepath=path)
    elif ext == ".fbx":
        ops.import_scene.fbx(filepath=path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return [o for o in bpy.data.objects if o not in before]


def single_mesh(imported):
    """Flatten the import into one mesh object with all transforms baked in."""
    meshes = [o for o in imported if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("The file contains no mesh object.")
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
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.shade_smooth()
    return obj


def world_bounds(obj):
    """Bounding box from the vertices themselves; valid because all transforms are baked in."""
    flat = [0.0] * (len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", flat)
    low = Vector((min(flat[0::3]), min(flat[1::3]), min(flat[2::3])))
    high = Vector((max(flat[0::3]), max(flat[1::3]), max(flat[2::3])))
    return low, high


def place_at_origin(obj):
    """Scale to OBJECT_HEIGHT and move the bounding box onto the world origin. Returns (low, high)."""
    if OBJECT_YAW:
        obj.data.transform(Matrix.Rotation(math.radians(OBJECT_YAW), 4, "Z"))
    low, high = world_bounds(obj)
    size = high - low
    centre = (low + high) / 2
    offset = -centre if ORIGIN_MODE == "center" else Vector((-centre.x, -centre.y, -low.z))
    scale = OBJECT_HEIGHT / size.z if OBJECT_HEIGHT else 1.0
    # The transforms are already baked, so editing the mesh also puts the object's pivot at the origin.
    obj.data.transform(Matrix.Scale(scale, 4) @ Matrix.Translation(offset))
    obj.matrix_world = Matrix.Identity(4)
    obj.data.update()
    return world_bounds(obj)


def apply_colour_material(obj):
    """One Principled material driven by the vertex colours, so the lighting is the only variable."""
    mat = bpy.data.materials.new("ShowcaseMaterial")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = MATERIAL_ROUGHNESS
    specular = "Specular IOR Level" if "Specular IOR Level" in shader.inputs else "Specular"
    shader.inputs[specular].default_value = MATERIAL_SPECULAR
    attributes = obj.data.color_attributes
    if len(attributes):
        node = nodes.new("ShaderNodeVertexColor")
        node.layer_name = attributes[0].name
        links.new(node.outputs["Color"], shader.inputs["Base Color"])
    else:
        print("Warning: the mesh has no vertex colours; rendering it grey.")
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def fill_small_holes(obj):
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    boundary = [edge for edge in bm.edges if edge.is_boundary]
    filled = bmesh.ops.holes_fill(bm, edges=boundary, sides=FILL_HOLE_EDGES)["faces"]
    bmesh.ops.triangulate(bm, faces=filled)

    if FILL_TOUCHING_HOLE_VERTS:
        remaining = [edge for edge in bm.edges if edge.is_boundary]
        at_vertex = {}
        for edge in remaining:
            for vert in edge.verts:
                at_vertex.setdefault(vert, []).append(edge)
        seen = set()
        touching = 0
        for start in remaining:
            if start in seen:
                continue
            group, stack = [], [start]
            while stack:
                edge = stack.pop()
                if edge in seen:
                    continue
                seen.add(edge)
                group.append(edge)
                for vert in edge.verts:
                    stack.extend(at_vertex[vert])
            if len(group) <= FILL_TOUCHING_HOLE_VERTS:
                result = bmesh.ops.triangle_fill(bm, edges=group, use_beauty=True)
                touching += sum(isinstance(item, bmesh.types.BMFace) for item in result["geom"])
        print(f"Filled {touching} faces across holes that touch themselves.")

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    print(f"Filled {len(filled)} small holes.")


def read_vertex_colours(mesh):
    """One RGBA row per vertex from the first colour attribute (white when there is none)."""
    import numpy as np

    vertex_count = len(mesh.vertices)
    colours = np.ones((vertex_count, 4))
    attributes = mesh.color_attributes
    if len(attributes):
        attribute = attributes[0]
        raw = np.empty(len(attribute.data) * 4)
        attribute.data.foreach_get("color", raw)
        raw = raw.reshape(-1, 4)
        if attribute.domain == "POINT":
            colours = raw
        else:
            corner_vertex = np.empty(len(mesh.loops), dtype=np.int64)
            mesh.loops.foreach_get("vertex_index", corner_vertex)
            colours = np.zeros((vertex_count, 4))
            np.add.at(colours, corner_vertex, raw)
            colours /= np.maximum(np.bincount(corner_vertex, minlength=vertex_count), 1)[:, None]
    return colours


def smooth_surface(obj):
    modifier = obj.modifiers.new("Smooth", "SMOOTH")
    modifier.factor = SMOOTH_FACTOR
    modifier.iterations = SMOOTH_ITERATIONS


def smooth_points(obj):
    """Move every vertex towards the mean of its nearest vertices; neighbours are found once, up front."""
    import numpy as np
    from mathutils.kdtree import KDTree

    vertices = obj.data.vertices
    count = len(vertices)
    flat = np.empty(count * 3, dtype=np.float64)
    vertices.foreach_get("co", flat)
    points = flat.reshape(count, 3)
    tree = KDTree(count)
    for index, point in enumerate(points):
        tree.insert(point, index)
    tree.balance()
    neighbours = np.array([[hit[1] for hit in tree.find_n(point, SMOOTH_POINT_NEIGHBOURS)] for point in points])
    for _ in range(SMOOTH_POINT_ITERATIONS):
        points = 0.5 * points + 0.5 * points[neighbours].mean(axis=1)
    vertices.foreach_set("co", points.ravel())
    obj.data.update()


def find_points_mesh(points_path):
    if POINTS_MESH_PATH:
        return POINTS_MESH_PATH if os.path.isfile(POINTS_MESH_PATH) else None
    folder, name = os.path.split(points_path)
    for word in ("points", "point"):
        if word in name:
            head, _, tail = name.rpartition(word)
            candidate = os.path.join(folder, head + "mesh" + tail)
            if os.path.isfile(candidate):
                return candidate
    return None


def sample_points_from_surface(obj, count):
    """A new points object with `count` vertices spread evenly over the surface (modifiers included), with colours."""
    import numpy as np

    surface = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = surface.to_mesh()
    mesh.calc_loop_triangles()
    vertex_count = len(mesh.vertices)
    flat = np.empty(vertex_count * 3)
    mesh.vertices.foreach_get("co", flat)
    positions = flat.reshape(-1, 3)
    triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    triangles = triangles.reshape(-1, 3)

    colours = read_vertex_colours(mesh)
    surface.to_mesh_clear()

    corners = positions[triangles]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    chosen = rng.choice(len(triangles), size=count, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    weights = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], axis=1)
    sampled = (corners[chosen] * weights[:, :, None]).sum(axis=1)
    sampled_colours = (colours[triangles[chosen]] * weights[:, :, None]).sum(axis=1)

    cloud = bpy.data.meshes.new("SampledPoints")
    cloud.from_pydata(sampled.tolist(), [], [])
    colour = cloud.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    colour.data.foreach_set("color", sampled_colours.ravel())
    cloud_obj = bpy.data.objects.new("SampledPoints", cloud)
    bpy.context.scene.collection.objects.link(cloud_obj)
    return cloud_obj


def points_as_spheres(obj, radius):
    """A mesh with no faces renders as nothing; Mesh to Points turns each vertex into a small sphere."""
    group = bpy.data.node_groups.new("PointsAsSpheres", "GeometryNodeTree")
    group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    source = group.nodes.new("NodeGroupInput")
    target = group.nodes.new("NodeGroupOutput")
    to_points = group.nodes.new("GeometryNodeMeshToPoints")
    to_points.inputs["Radius"].default_value = radius
    set_material = group.nodes.new("GeometryNodeSetMaterial")
    set_material.inputs["Material"].default_value = obj.data.materials[0]
    group.links.new(source.outputs[0], to_points.inputs["Mesh"])
    group.links.new(to_points.outputs["Points"], set_material.inputs["Geometry"])
    group.links.new(set_material.outputs["Geometry"], target.inputs[0])
    obj.modifiers.new("PointsAsSpheres", "NODES").node_group = group


# --------------------------------------------------------------------------------------
# Scene, camera, lights
# --------------------------------------------------------------------------------------
def direction(azimuth, elevation):
    az, el = math.radians(azimuth), math.radians(elevation)
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))


def track_to(obj, target):
    constraint = obj.constraints.new("TRACK_TO")
    constraint.target = target
    constraint.track_axis = "TRACK_NEGATIVE_Z"
    constraint.up_axis = "UP_Y"


def use_gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type != "CPU"]
        if gpus:
            for device in prefs.devices:
                device.use = device.type != "CPU"
            scene.cycles.device = "GPU"
            return kind
    return None


def configure_render(scene):
    render = scene.render
    render.resolution_x, render.resolution_y = RESOLUTION
    render.resolution_percentage = 100
    render.film_transparent = TRANSPARENT
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA" if TRANSPARENT else "RGB"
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
    world = bpy.data.worlds.new("Studio")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (*BACKGROUND, 1.0)
    background.inputs["Strength"].default_value = WORLD_STRENGTH
    scene.world = world


def add_floor(scene, low, radius):
    half = radius * 400
    mesh = bpy.data.meshes.new("Floor")
    mesh.from_pydata([(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)], [], [(0, 1, 2, 3)])
    floor = bpy.data.objects.new("Floor", mesh)
    floor.location = (0.0, 0.0, low.z)
    scene.collection.objects.link(floor)
    mat = bpy.data.materials.new("Floor")
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (0.6, 0.6, 0.62, 1.0)
    shader.inputs["Roughness"].default_value = 1.0
    mesh.materials.append(mat)
    # Cycles can blend the floor into the backdrop so only the shadows stay visible; no horizon line.
    floor.is_shadow_catcher = ENGINE.upper() == "CYCLES"


class Studio:
    def __init__(self, scene, low, high):
        self.scene = scene
        self.focus = (low + high) / 2
        self.radius = (high - low).length / 2
        self.lights = []

        self.target = bpy.data.objects.new("Target", None)
        self.target.location = self.focus
        scene.collection.objects.link(self.target)

        data = bpy.data.cameras.new("Camera")
        data.lens = LENS_MM
        self.camera = bpy.data.objects.new("Camera", data)
        scene.collection.objects.link(self.camera)
        scene.camera = self.camera
        track_to(self.camera, self.target)

        # Fit the bounding sphere in the narrower field of view, with a margin.
        width = data.sensor_width
        half_fov = math.atan(width / 2 / LENS_MM)
        self.camera_distance = self.radius / math.sin(half_fov) * FRAME_MARGIN

    def place_camera(self, azimuth, elevation=CAMERA_ELEVATION):
        self.camera.location = self.focus + direction(azimuth, elevation) * self.camera_distance

    def set_lights(self, specs, camera_azimuth):
        for light in self.lights:
            bpy.data.objects.remove(light)
        self.lights = []
        distance = LIGHT_DISTANCE * self.radius
        for k, spec in enumerate(specs):
            data = bpy.data.lights.new(f"Light{k}", "AREA")
            data.shape = "SQUARE"
            data.size = spec["size"] * self.radius
            data.color = spec.get("color", (1.0, 1.0, 1.0))
            # Area-light irradiance falls with distance squared, so scale power to hold exposure.
            data.energy = spec["power"] * LIGHT_GAIN * (distance / 3.0) ** 2
            light = bpy.data.objects.new(f"Light{k}", data)
            light.location = self.focus + direction(camera_azimuth + spec["azimuth"], spec["elevation"]) * distance
            self.scene.collection.objects.link(light)
            track_to(light, self.target)
            self.lights.append(light)


def main():
    if not OBJECT_PATH:
        raise ValueError("Set OBJECT_PATH in SHOWCASE_SETTINGS or pass a mesh path after --.")
    out_dir = OUTPUT_DIR or os.path.join(os.path.dirname(os.path.abspath(OBJECT_PATH)), "showcase")
    os.makedirs(out_dir, exist_ok=True)

    clear_scene()
    scene = bpy.context.scene
    configure_render(scene)
    build_world(scene)

    with viewport_context():
        obj = single_mesh(import_object(OBJECT_PATH))
    point_count = len(obj.data.vertices) if not len(obj.data.polygons) else 0
    if point_count and POINTS_FROM_MESH:
        source = find_points_mesh(OBJECT_PATH)
        if source:
            mesh_data = obj.data
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(mesh_data)
            with viewport_context():
                obj = single_mesh(import_object(source))
            print(f"Points are sampled from {source}")
        else:
            print("No matching mesh found for the points file; rendering its own points.")
    if not KEEP_SOURCE_MATERIALS or point_count:
        apply_colour_material(obj)
    low, high = place_at_origin(obj)
    if not len(obj.data.polygons):
        if SMOOTH_POINTS:
            smooth_points(obj)
        points_as_spheres(obj, POINT_RADIUS * (high.z - low.z))
        print(f"No faces: drawing {len(obj.data.vertices)} points as spheres.")
    else:
        if FILL_HOLE_EDGES:
            fill_small_holes(obj)
        if SMOOTH_MESH:
            smooth_surface(obj)
        if point_count:
            surface, obj = obj, sample_points_from_surface(obj, int(point_count * POINTS_DENSITY))
            surface_data = surface.data
            bpy.data.objects.remove(surface)
            bpy.data.meshes.remove(surface_data)
            apply_colour_material(obj)
            points_as_spheres(obj, POINT_RADIUS * (high.z - low.z) / math.sqrt(POINTS_DENSITY))
            print(f"Drawing {len(obj.data.vertices)} points sampled from the mesh as spheres.")
    print(f"Object bounds after centring: {tuple(round(v, 3) for v in low)} to {tuple(round(v, 3) for v in high)}")

    studio = Studio(scene, low, high)
    if FLOOR:
        add_floor(scene, low, studio.radius)

    def render(name):
        scene.render.filepath = os.path.join(out_dir, name + ".png")
        bpy.ops.render.render(write_still=True)
        print("Rendered", scene.render.filepath)

    if RENDER_TURNTABLE:
        for angle in TURNTABLE_ANGLES:
            studio.place_camera(angle)
            studio.set_lights(LIGHT_PRESETS[TURNTABLE_LIGHTS], angle)
            render(f"turntable_{int(angle):03d}")

    if RENDER_LIGHT_PRESETS:
        studio.place_camera(HERO_AZIMUTH)
        for name, specs in LIGHT_PRESETS.items():
            studio.set_lights(specs, HERO_AZIMUTH)
            render(f"light_{name}")

    if RENDER_LIGHT_SWEEP:
        studio.place_camera(HERO_AZIMUTH)
        for step in range(SWEEP_STEPS):
            key = dict(SWEEP_KEY, azimuth=360.0 * step / SWEEP_STEPS)
            studio.set_lights([key], HERO_AZIMUTH)
            render(f"sweep_{step:02d}")

    print("Images written to", out_dir)


main()
