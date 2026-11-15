# Inverse-rendering pipeline

Photographs of one object -> albedo and shading -> VGGT depth and cameras -> SAM3 masks, point cloud and mesh -> Blender renders.

| File | Purpose |
|---|---|
| `inverse_rendering_pipeline.ipynb` | The whole pipeline in one notebook |
| `blender_render_showcase.py` | Blender script: renders a reconstructed object under different views and lights (run by the notebook, or alone) |
| `blender_render_photos.py` | Blender script: makes test photographs from downloaded `.glb` / `.gltf` models, to use as pipeline input |
| `requirements.txt` | Python packages for the `.venv` |

## 1. Requirements

- Windows, an NVIDIA GPU with CUDA (developed on an RTX A3000 with 6 GB), Python 3.13.
- Blender 4.5 at `C:\Program Files\Blender Foundation\Blender 4.5\blender.exe` (any 4.x works; change `BLENDER_EXE` in the notebook).
- A Hugging Face login with access to the gated SAM3 checkpoint (`.\.venv\Scripts\hf.exe auth login`). VGGT-1B (about 5 GB) downloads automatically on the first local run.
- The trained albedo checkpoint (`ALBEDO_CKPT` in the notebook).
- If you are behind a proxy, start it before installing; `pip` and the model downloads use `http_proxy` / `https_proxy`.

### Environment

The `.venv` in this folder is already set up. To rebuild it:

```powershell
cd C:\Users\FRD3BP\Documents\_DIPLOMATERV\diplomawork-inverse-rendering\__final_pipeline
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`numpy` must stay at 1.26.4 (SAM3 and VGGT require `numpy<2`), which is why `requirements.txt` pins `pandas`, `tifffile`, `scikit-image` and `scikit-learn` too.

## 2. The notebook: `inverse_rendering_pipeline.ipynb`

1. Open it in VS Code and select the `.venv` in this folder as the kernel.
2. Edit the settings cell (the first code cell). Normally only `INPUT_DIR`, `OUTPUT_DIR` and `TEXT_PROMPT` change.
3. Run all cells in order.

`INPUT_DIR` is a folder with several photographs of **one** object taken from different sides (or a single file; reconstruction needs several views). Photos taken with a phone are rotated upright automatically (EXIF).

### Output folders (under `OUTPUT_DIR`)

| Folder | Contents |
|---|---|
| `input/` | Upright photos, longest side limited to `MAX_SIDE`. Used by the albedo network and VGGT. For the Gradio demo, upload these. |
| `albedo/` | `<name>_albedo.png`, `<name>_shading.png` |
| `vggt/` | `predictions.npz` |
| `sam3_open3d/` | Point clouds (`object_multiview_rgb_world.ply`, `object_soft_palette_smoothed.ply`), fused and hole-filled meshes, metadata, `renders/` |
| `blender/` | Blender export (`object_blender_mesh.ply`, `object_blender_mesh.glb`, `object_blender_points.ply`) and the renders in `showcase_mesh/` (and `showcase_points/`) |

Albedo and VGGT skip themselves when their output exists (`REUSE_EXISTING = True`). Set it to `False` to recompute.

### Settings

**Paths and control**

| Setting | Meaning |
|---|---|
| `INPUT_DIR`, `OUTPUT_DIR` | Photo folder and result folder |
| `TEXT_PROMPT` | SAM3 text prompt naming the object, e.g. `"chicken plush"` |
| `ALBEDO_CKPT` | Albedo checkpoint (`best.pt`) |
| `BLENDER_EXE`, `BLENDER_SCRIPT` | Blender executable and the showcase script |
| `RUN_ALBEDO`, `RUN_VGGT`, `RUN_BLENDER` | Switch stages on or off |
| `REUSE_EXISTING` | Skip albedo / VGGT when their files exist |
| `SHOW_3D_WINDOWS` | Open the native Open3D windows (each blocks until closed). Off by default |
| `STOP_AFTER_MASKS` | Stop after the mask and albedo previews so they can be inspected |

**Stage 0/1: photos and albedo**

| Setting | Meaning |
|---|---|
| `MAX_SIDE` | Longest image side in pixels (0 keeps the original size) |
| `ALBEDO_LOG_SHADING` | The checkpoint uses the `exp()` shading head (`True` for the current checkpoint) |
| `ALBEDO_GAIN` | Brightens the albedo by this factor and darkens the shading equally |
| `ALBEDO_PERCENTILE` | If above 0 (e.g. 99), auto-exposes the albedo so this luminance percentile maps to 1.0 |

**Stage 2: VGGT**

| Setting | Meaning |
|---|---|
| `VGGT_MODE` | `"local"` runs VGGT in the notebook. `"manual"` loads a `.npz` saved from the Gradio demo |
| `VGGT_NPZ` | Manual mode: path to that `.npz` (albedo images are matched to its views and orientation automatically) |
| `VGGT_MODEL_ID` | Hugging Face model, default `facebook/VGGT-1B` |
| `VGGT_HALF_WEIGHTS` | `None` = half-precision weights on GPUs with less than 12 GB; `True` / `False` forces it |

**Stage 3: masks and reconstruction**

| Setting | Meaning |
|---|---|
| `ALBEDO_ROTATE_DEG` | `None` detects the albedo orientation; or 0 / 90 / 180 / 270 |
| `USE_ALBEDO_FOR_COLOR` | `False` takes colour from the photographs instead of the albedo |
| `VIEW_INDICES` | `None` uses all views; `[0, 1]` uses a subset |
| `REFINE_MASK_WITH_DEPTH` | Removes mask pixels whose depth disagrees with the rest of the object |
| `MASK_ERODE_PX`, `DEPTH_CONF_PERCENTILE`, `DEPTH_EDGE_RELATIVE`, `MIN_VIEW_COS`, `MIN_COMPONENT_FRACTION` | Per-pixel preselection; each removes geometry, 0 disables it. Check the coloured rejection map before tightening |
| `REFINE_POSES_WITH_ICP`, `ICP_CORRESPONDENCE_FRACTION`, `ICP_ITERATIONS` | Rigid pose refinement. Duplicated features (two beaks, three eyes) mean poses disagree. A printed fitness below about 0.3 means that view did not register; drop it with `VIEW_INDICES` |
| `USE_TSDF_FUSION`, `TSDF_VOXEL_FRACTION` | Fuses depth into one surface (and gives the mesh). Resolution is `1 / fraction`, capped at 512; smaller values keep more detail and use much more memory |
| `VOXEL_SIZE`, `REMOVE_OUTLIERS` | Optional downsampling and statistical outlier removal |
| `YELLOW_B_MIN`, `BLACK_L_MAX`, `BLACK_CHROMA_MAX` | Colour families used for exposure matching between views |
| `MATCH_RADIUS_FRACTION`, `MIN_MATCHES`, `MAX_SAMPLES`, `MAX_GAIN` | Per-view exposure gain solve. Albedo is only defined up to a scale, so this matters |
| `RECOLOR_*` | Direct albedo sampling at each fused point (visibility depth tolerance, minimum view angle, exposure gains) |
| `PALETTE_*` | Soft palette: strength, number of shades, family count range, colour tolerance |
| `SMOOTH_RADIUS_FRACTION`, `LAB_COLOR_SIGMA`, `NORMAL_SIMILARITY_MIN`, `BLEND_STRENGTH`, `SMOOTH_ITERATIONS` | Colour evening (bilateral in CIELAB). Larger sigma or blend evens more; smaller keeps texture |
| `FAMILY_VOTE_RADIUS_FRACTION`, `VOTE_ITERATIONS` | Majority vote of the colour family in each neighbourhood |
| `RENDER_FINAL_TURNTABLE`, `RENDER_STAGE_COMPARISON`, `RENDER_HOLE_COMPARISON` | Optional Open3D preview renders in `sam3_open3d/renders` (need a desktop session) |
| `RENDER_ANGLES`, `FINAL_ANGLES`, `RENDER_ELEVATION`, `RENDER_WIDTH/HEIGHT`, `RENDER_POINT_SIZE`, `RENDER_ZOOM` | Preview render look |
| `RENDER_FLIP_UP`, `RENDER_ROLL`, `RENDER_UP_MODE` | Fix the object's orientation. VGGT's world axes are the first camera's, so the object's up axis is estimated from the cameras: `"camera_up"` (default) averages their up vectors and works with several elevation rings if the photos were held upright; `"orbit_plane"` uses the plane the cameras orbit in (single ring only). Set `RENDER_FLIP_UP = True` if it comes out upside down |
| `RUN_HOLE_FILL`, `HOLE_MIN_RADIUS_FRACTION`, `HOLE_MAX_RADIUS_FRACTION` | Hole filling. Only boundaries with a radius between min and max (relative to the object size) are patched; larger openings stay open. Read the printed table of filled and skipped boundaries |
| `HOLE_METHOD`, `HOLE_POISSON_DEPTH`, `HOLE_DENSITY_QUANTILE`, `HOLE_NKSR_VOXEL_FRACTION` | `"poisson"` (screened Poisson, built into Open3D) or `"nksr"` (Neural Kernel Surface Reconstruction; Linux only, needs the `nksr` package and CUDA). NKSR falls back to Poisson when unavailable |
| `HOLE_BALL_SCALE`, `HOLE_SEAM_FRACTION`, `HOLE_COLOR_NEIGHBOURS` | Patch extent around a hole, overlap with the existing mesh, and colour interpolation of the patch |
| `BLENDER_HEIGHT`, `BLENDER_ORIGIN` | Size and origin of the Blender export (`"center"` or `"base"`) |
| `BLENDER_EXPORT_MESH`, `BLENDER_EXPORT_POINTS`, `BLENDER_POINT_FACTOR` | What is exported for Blender; the point cloud is sampled from the mesh |

**Stage 4: Blender renders**

| Setting | Meaning |
|---|---|
| `BLENDER_RENDER_TARGETS` | `["mesh"]`, `["points"]` or both |
| `BLENDER_SETTINGS` | Dictionary passed to `blender_render_showcase.py`; see section 3 |

### Tips

- Look at the mask previews and the "photograph - albedo" plots before trusting the result. A mask that includes background becomes object geometry.
- If the albedo step stops with a low edge correlation, the albedo images and VGGT views are not the same captures on the same grid.
- Running out of GPU memory: lower `MAX_SIDE`, use fewer views, or keep `VGGT_HALF_WEIGHTS` on. Each model is freed after its stage.

## 3. `blender_render_showcase.py`

Renders one reconstructed object alone in an empty scene: object, camera and lights. Three sets of images:

- `turntable_*`: several sides under one soft key light
- `light_*`: one view under different lighting setups (`ambient_only`, `soft_key`, `three_point`, `side_light`, `top_down`, `warm_cool`)
- `sweep_*`: one key light circling the object

### Run

From the notebook (stage 4), or alone:

```powershell
& "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" -b -P blender_render_showcase.py -- C:\path\to\object_blender_mesh.ply
```

Images go to a `showcase` folder next to the object unless `OUTPUT_DIR` is set. Supported files: `.ply`, `.obj`, `.stl`, `.fbx`, `.glb`, `.gltf`. In the Blender Scripting tab the script clears the open scene and renders from it.

When run from the notebook, any constant below can be set through `BLENDER_SETTINGS` (JSON passed in the `SHOWCASE_SETTINGS` environment variable). To run alone, edit the constants at the top of the script, or point `SHOWCASE_SETTINGS` at a JSON file of overrides.

### Parameters

| Setting | Meaning |
|---|---|
| `OBJECT_PATH`, `OUTPUT_DIR` | Input file and output folder |
| `ORIGIN_MODE` | `"center"` or `"base"`: where the bounding box sits on the origin |
| `OBJECT_HEIGHT` | Object height in Blender units (0 keeps the imported size) |
| `OBJECT_YAW` | Degrees about Z; turns the front of the object towards the camera |
| `ENGINE`, `SAMPLES`, `RESOLUTION`, `USE_GPU` | `"CYCLES"` (accurate) or `"EEVEE"` (fast), samples, image size, GPU with CPU fallback |
| `VIEW_TRANSFORM`, `EXPOSURE` | `"Standard"` keeps colours; `"AgX"` / `"Filmic"` roll off highlights |
| `BACKGROUND`, `WORLD_STRENGTH` | Backdrop colour, which is also the ambient light; ambient strength |
| `TRANSPARENT`, `FLOOR` | RGBA output with empty background; invisible floor that only shows the key light's shadow |
| `MATERIAL_ROUGHNESS`, `MATERIAL_SPECULAR` | Material of vertex-coloured meshes (lower roughness = shinier) |
| `FILL_HOLE_EDGES`, `FILL_TOUCHING_HOLE_VERTS` | Closes small mesh holes inside Blender (0 turns it off); the vase mouth or base edge stay open if they are larger |
| `SMOOTH_MESH`, `SMOOTH_ITERATIONS`, `SMOOTH_FACTOR` | Smooths scan noise. More iterations also shrink thin parts slowly |
| `POINTS_FROM_MESH`, `POINTS_DENSITY`, `POINT_RADIUS` | A points file is rendered from its matching mesh, with this many times the points, drawn as spheres |
| `LENS_MM`, `CAMERA_ELEVATION`, `HERO_AZIMUTH`, `FRAME_MARGIN` | Camera. Azimuth 0 = front, positive turns towards +X |
| `RENDER_TURNTABLE`, `TURNTABLE_ANGLES`, `TURNTABLE_LIGHTS` | Turntable set and its light preset |
| `RENDER_LIGHT_PRESETS`, `LIGHT_PRESETS` | Lighting set; each preset is a list of lights (azimuth relative to the camera, elevation, power, size, optional colour) |
| `RENDER_LIGHT_SWEEP`, `SWEEP_STEPS`, `SWEEP_KEY` | Light sweep and its key light |
| `LIGHT_GAIN`, `LIGHT_DISTANCE` | Multiplies every light's power; light distance in object radii |

## 4. `blender_render_photos.py`

Makes synthetic "photographs" of downloaded `.glb` / `.gltf` models: each object is scaled to a common size, stood on a floor, lit by an ambient world plus one weak spotlight, and photographed from a ring of camera positions. The object's materials and textures are kept. Use the result as pipeline input when you want inputs with a known object.

& "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" -b -P .\blender_render_photos.py

### Run

```powershell
# One or several objects given on the command line
& "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" -b -P blender_render_photos.py -- C:\models\chair.glb C:\models\lamp.glb

# Or fill the OBJECTS list at the top of the script and run without arguments
& "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" -b -P blender_render_photos.py
```

Output: `synthetic_photos\<object name>\view_000.png, view_001.png, ...` next to the script (or `OUTPUT_DIR`). Set a folder as `INPUT_DIR` in the notebook to process it. Prefer `.glb` (one self-contained file); a `.gltf` needs its `.bin` and texture files next to it. Models made of several parts or nodes are merged into one object.

### Parameters

| Setting | Meaning |
|---|---|
| `OBJECTS` | One path or a list. An entry can be a dict with per-object overrides: `{"path": "...", "yaw": 90}` |
| `OUTPUT_DIR` | Output folder (empty = `synthetic_photos` next to the script) |
| `OBJECT_YAW` | Degrees about Z after import; turns the object's front |
| `OBJECT_SIZE`, `SIZE_REFERENCE` | Every object is scaled to this size by its `"largest"` side or its `"height"`. Downloads come in arbitrary units, so this makes all objects comparable |
| `FORCE_SMOOTH` | Smooth every face instead of using the file's normals |
| `MATERIAL_ROUGHNESS`, `MATERIAL_METALLIC` | Override the materials; `None` keeps the file's value. Metallic defaults to 0 because inverse rendering assumes mostly diffuse surfaces (a metallic texture map is left alone) |
| `FALLBACK_COLOR` | Colour used when the model has no material |
| `ENGINE`, `SAMPLES`, `RESOLUTION`, `USE_GPU`, `VIEW_TRANSFORM`, `EXPOSURE` | Render quality and tone mapping; same meaning as in the showcase script |
| `AMBIENT_COLOR`, `AMBIENT_STRENGTH` | Ambient light on the object |
| `BACKGROUND_LEVEL`, `GROUND_LEVEL` | Constant grey the camera sees above and below the horizon, independent of the ambient light |
| `FLOOR`, `FLOOR_COLOR`, `OBJECT_ELEVATION` | Matte floor that catches the object's shadow; the object is lifted `OBJECT_ELEVATION` above it. The floor is invisible to the object's own lighting and to views from below, so the underside stays lit |
| `SPOTLIGHTS` | List of spotlights. Each: `azimuth` (0 = front, positive towards +X), `elevation`, `strength`, `size` (radius in object radii; larger = softer shadow), `cover` (how many object radii the light cone covers), `blend` (cone edge softness), optional `color` |
| `LIGHT_DISTANCE`, `LIGHT_FOLLOWS_CAMERA` | Light distance in object radii. The lights are fixed in the world by default, like a real room; `True` makes their azimuth relative to the camera |
| `LENS_MM`, `VIEW_RINGS`, `AZIMUTH_START` | Camera. `VIEW_RINGS` is a list of `(elevation, number of views)`, e.g. `[(20, 8)]` or `[(20, 6), (60, 4), (-60, 4)]` (negative elevation = from below); every second ring is shifted by half a step |
| `FRAME_FILL` | The object fills at most this fraction of the frame along its tightest axis. One distance is used for all views |

`strength` of a spotlight is the brightness a white surface facing it gets, where 1.0 is white. The default 0.5 adds half of white on top of the ambient light, a weak key light.

For the pipeline, keep neighbouring views at most about 45 degrees apart so VGGT has overlap, and prefer a single elevation ring; the object's up axis is recovered from the plane the cameras orbit in, which two very different elevations can disturb.

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `pip` or model downloads fail with `ProxyError` | Start the proxy that `http_proxy` / `https_proxy` point to |
| SAM3 checkpoint download fails | Log in to Hugging Face and request access to the SAM3 model |
| `numpy` / `pandas` import errors | Keep `numpy==1.26.4` and the pinned packages in `requirements.txt` |
| Blender renders nothing or crashes | Run the script by hand (commands above) and read the console; try `ENGINE = "EEVEE"` or `USE_GPU = False` |
| Open3D preview renders fail or are blank | They need a desktop session; set `RENDER_VISIBLE = True` and leave the window alone, or switch the preview renders off |
| Object is on its side or upside down in Blender | `RENDER_FLIP_UP`, `RENDER_ROLL` in the notebook, or `OBJECT_YAW` in the Blender script |
