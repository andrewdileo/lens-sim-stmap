import math
import os
import re
import sys

import bpy
import numpy as np
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


# ---------------------------------------------------------------------------
# Lens Sim Discovery Helpers
# ---------------------------------------------------------------------------

def get_lens_sim_module():
    """Locate the currently loaded Lens Sim extension module."""
    preferred = (
        "bl_ext.superhivemarket_com.lens_sim",
        "bl_ext.user_default.lens_sim",
        "lens_sim",
    )
    for mod_name in preferred:
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "lens_trace") and hasattr(mod, "get_lens_data_active"):
            return mod
    for mod_name, mod in list(sys.modules.items()):
        if (
            mod is not None
            and (mod_name.endswith(".lens_sim") or mod_name == "lens_sim")
            and hasattr(mod, "lens_trace")
            and hasattr(mod, "get_lens_data_active")
        ):
            return mod
    return None


def get_active_lens_sim_camera(ls, context):
    """Return the active Lens Sim camera object if available."""
    cam = getattr(ls, "LensSim_Camera", None)
    if cam is not None:
        try:
            _ = cam.name
            if cam.type == "CAMERA":
                return cam
        except ReferenceError:
            cam = None

    scn_cam = context.scene.camera
    if scn_cam is not None and scn_cam.type == "CAMERA":
        return scn_cam
    return None


def sanitize_filename(name):
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned or "LensSim"


# ---------------------------------------------------------------------------
# Pure-NumPy Catmull-Rom Bicubic Resampling & 2D Grid Inversion
# ---------------------------------------------------------------------------

def _catmull_rom_weights(t):
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t3 + t2 - 0.5 * t
    w1 = 1.5 * t3 - 2.5 * t2 + 1.0
    w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
    w3 = 0.5 * t3 - 0.5 * t2
    return w0, w1, w2, w3


def bicubic_sample(grid, x_coords, y_coords):
    """
    Evaluate a 2D float64/float32 grid (ny, nx) at fractional index coordinates
    x_coords in [0, nx-1], y_coords in [0, ny-1] using Catmull-Rom bicubic interpolation.
    """
    ny, nx = grid.shape
    x_clamped = np.clip(x_coords, 0.0, nx - 1.0)
    y_clamped = np.clip(y_coords, 0.0, ny - 1.0)

    ix = np.floor(x_clamped).astype(np.int32)
    iy = np.floor(y_clamped).astype(np.int32)
    tx = x_clamped - ix
    ty = y_clamped - iy

    wx0, wx1, wx2, wx3 = _catmull_rom_weights(tx)
    wy0, wy1, wy2, wy3 = _catmull_rom_weights(ty)

    ix0 = np.clip(ix - 1, 0, nx - 1)
    ix1 = np.clip(ix, 0, nx - 1)
    ix2 = np.clip(ix + 1, 0, nx - 1)
    ix3 = np.clip(ix + 2, 0, nx - 1)

    iy0 = np.clip(iy - 1, 0, ny - 1)
    iy1 = np.clip(iy, 0, ny - 1)
    iy2 = np.clip(iy + 1, 0, ny - 1)
    iy3 = np.clip(iy + 2, 0, ny - 1)

    wx = (wx0, wx1, wx2, wx3)
    wy = (wy0, wy1, wy2, wy3)
    ixs = (ix0, ix1, ix2, ix3)
    iys = (iy0, iy1, iy2, iy3)

    out = np.zeros_like(x_clamped, dtype=np.float64)
    for j in range(4):
        row_acc = np.zeros_like(x_clamped, dtype=np.float64)
        yj = iys[j]
        for i in range(4):
            row_acc += wx[i] * grid[yj, ixs[i]]
        out += wy[j] * row_acc
    return out


def bicubic_upsample(grid, out_h, out_w):
    """Upsample a (ny, nx) grid to (out_h, out_w) using Nuke/Fusion half-pixel centers (i + 0.5) / N."""
    ny, nx = grid.shape
    xs = ((np.arange(out_w, dtype=np.float64) + 0.5) / out_w) * (nx - 1.0)
    ys = ((np.arange(out_h, dtype=np.float64) + 0.5) / out_h) * (ny - 1.0)
    xg, yg = np.meshgrid(xs, ys)
    return bicubic_sample(grid, xg, yg)


def fill_invalid_samples(u_grid, v_grid, valid_mask):
    """
    Fill any invalid (missed-ray) corner samples via smooth linear extrapolation
    from valid neighbors so the ST map has no NaNs or harsh zero-holes.
    """
    if np.all(valid_mask):
        return u_grid, v_grid

    ny, nx = valid_mask.shape
    u = u_grid.copy()
    v = v_grid.copy()
    valid = valid_mask.copy()

    # Iteratively grow valid region outward using neighbor averaging / linear extrapolation
    max_iters = max(ny, nx)
    for _ in range(max_iters):
        if np.all(valid):
            break
        invalid_ys, invalid_xs = np.where(~valid)
        changed = False
        new_valid = valid.copy()
        for y, x in zip(invalid_ys, invalid_xs):
            sum_u = 0.0
            sum_v = 0.0
            count = 0
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny1, nx1 = y + dy, x + dx
                if 0 <= ny1 < ny and 0 <= nx1 < nx and valid[ny1, nx1]:
                    # Try linear extrapolation if a second step inward is also valid
                    ny2, nx2 = y + 2 * dy, x + 2 * dx
                    if 0 <= ny2 < ny and 0 <= nx2 < nx and valid[ny2, nx2]:
                        sum_u += 2.0 * u[ny1, nx1] - u[ny2, nx2]
                        sum_v += 2.0 * v[ny1, nx1] - v[ny2, nx2]
                    else:
                        sum_u += u[ny1, nx1]
                        sum_v += v[ny1, nx1]
                    count += 1
            if count > 0:
                u[y, x] = sum_u / count
                v[y, x] = sum_v / count
                new_valid[y, x] = True
                changed = True
        valid = new_valid
        if not changed:
            break

    return u, v


def invert_st_grid(u_rect_grid, v_rect_grid, u_min, u_max, v_min, v_max, iterations=12):
    """
    Invert the forward (distort) map F(u_d, v_d) -> (u_r, v_r) defined on the coarse
    grid (ny, nx) over [u_min, u_max] x [v_min, v_max] using damped 2D Newton-Raphson.

    Returns (u_dist_grid, v_dist_grid) evaluated at rectilinear output coordinates
    (u_r, v_r) spanning [u_min, u_max] x [v_min, v_max].
    """
    ny, nx = u_rect_grid.shape
    span_u = u_max - u_min
    span_v = v_max - v_min

    # Target rectilinear coordinates on the same coarse grid
    u_target_1d = np.linspace(u_min, u_max, nx, dtype=np.float64)
    v_target_1d = np.linspace(v_min, v_max, ny, dtype=np.float64)
    u_target, v_target = np.meshgrid(u_target_1d, v_target_1d)

    # Initial guess: identity (u_d = u_target, v_d = v_target)
    u_d = u_target.copy()
    v_d = v_target.copy()

    eps_idx = 0.25
    du_idx = eps_idx * span_u / max(nx - 1, 1)
    dv_idx = eps_idx * span_v / max(ny - 1, 1)

    for _ in range(iterations):
        gx = (u_d - u_min) / span_u * (nx - 1)
        gy = (v_d - v_min) / span_v * (ny - 1)

        f_u = bicubic_sample(u_rect_grid, gx, gy)
        f_v = bicubic_sample(v_rect_grid, gx, gy)

        err_u = f_u - u_target
        err_v = f_v - v_target

        # Finite-difference Jacobian of F w.r.t. (u_d, v_d)
        f_u_px = bicubic_sample(u_rect_grid, gx + eps_idx, gy)
        f_u_mx = bicubic_sample(u_rect_grid, gx - eps_idx, gy)
        f_v_px = bicubic_sample(v_rect_grid, gx + eps_idx, gy)
        f_v_mx = bicubic_sample(v_rect_grid, gx - eps_idx, gy)

        f_u_py = bicubic_sample(u_rect_grid, gx, gy + eps_idx)
        f_u_my = bicubic_sample(u_rect_grid, gx, gy - eps_idx)
        f_v_py = bicubic_sample(v_rect_grid, gx, gy + eps_idx)
        f_v_my = bicubic_sample(v_rect_grid, gx, gy - eps_idx)

        j11 = (f_u_px - f_u_mx) / (2.0 * du_idx)
        j21 = (f_v_px - f_v_mx) / (2.0 * du_idx)
        j12 = (f_u_py - f_u_my) / (2.0 * dv_idx)
        j22 = (f_v_py - f_v_my) / (2.0 * dv_idx)

        det = j11 * j22 - j12 * j21
        safe_det = np.where(np.abs(det) > 1e-8, det, np.where(det >= 0.0, 1e-8, -1e-8))

        step_u = (j22 * err_u - j12 * err_v) / safe_det
        step_v = (-j21 * err_u + j11 * err_v) / safe_det

        # Clamp per-iteration step for stability near extreme fisheye edges
        step_u = np.clip(step_u, -0.15 * span_u, 0.15 * span_u)
        step_v = np.clip(step_v, -0.15 * span_v, 0.15 * span_v)

        u_d -= step_u
        v_d -= step_v

    return u_d, v_d


# ---------------------------------------------------------------------------
# Lens Sim Optical Chief-Ray Tracer
# ---------------------------------------------------------------------------

def _get_anamorphic_sensor_scales(ls):
    """
    Mirror Lens Sim's OSL sensor unsqueeze scaling (lines 4432-4458 of lens_sim/__init__.py)
    so anamorphic lenses produce exact ST maps.
    """
    scale_x = 1.0
    scale_y = 1.0
    try:
        unsqueeze = ls.get_prop("unsqueeze")
    except Exception:
        unsqueeze = False

    if not unsqueeze:
        return scale_x, scale_y

    try:
        squeeze_override = float(ls.get_prop("squeeze factor override"))
    except Exception:
        squeeze_override = 0.0

    try:
        squeeze_override_x = float(ls.get_prop("squeeze factor override x"))
    except Exception:
        squeeze_override_x = 0.0

    try:
        squeeze_avg = float(ls.get_prop("squeeze factor avg"))
        if squeeze_avg <= 0.0:
            squeeze_avg = 1.0
    except Exception:
        squeeze_avg = 1.0

    try:
        squeeze_add = float(ls.get_prop("squeeze factor add"))
    except Exception:
        squeeze_add = 0.0

    try:
        anamorph_emu = float(ls.get_prop("anamorph emulator squeeze factor"))
        if anamorph_emu <= 0.0:
            anamorph_emu = 1.0
    except Exception:
        anamorph_emu = 1.0

    if squeeze_override != 0.0:
        squeeze_factor = squeeze_override
        squeeze_factor_avg = squeeze_override
    else:
        squeeze_factor = squeeze_avg * anamorph_emu + squeeze_add
        squeeze_factor_avg = squeeze_avg + squeeze_add

    if squeeze_factor == 0.0:
        squeeze_factor = 1.0

    if squeeze_override_x != 0.0:
        scale_x = squeeze_override_x
    else:
        scale_x = squeeze_factor_avg / squeeze_factor
    scale_y = squeeze_factor_avg
    return scale_x, scale_y


def _trace_single_sensor_point(ls, sx, sy, sensor_p, focus_d, lens_data, f_stop, ignore_dia):
    """
    Trace a single chief ray from sensor position (sx, sy) through the Lens Sim glass stack
    and intersect with the focus plane at x = -focus_d.
    Returns (valid: bool, world_x: float, world_y: float).
    """
    ray_p = ls.vec3(sensor_p, sy, sx)
    ray_n = ls.vec3(-1.0, 0.0, 0.0)
    ray_n = ls.apply_ray_guiding(ray_p, ray_n, f_stop, True, False, False)

    out_p, out_n, _rays, _ap_p, hit = ls.lens_trace(
        ray_p,
        ray_n,
        True,          # trace_backwards (sensor -> world)
        lens_data,
        [],            # isolate_lens
        ignore_dia,
        True,          # ignore_aperture (chief ray)
        ignore_internal_reflection=False,
    )
    if hit == 0:
        return False, 0.0, 0.0

    plane_normal = ls.vec3(1.0, 0.0, 0.0)
    plane_point = ls.vec3(-focus_d, 0.0, 0.0)
    hit_p = ls.rayPlaneIntersect(out_p, out_n, plane_normal, plane_point)

    # Real lens inverts the image; negate hit_z (X) and hit_y (Y) to align with upright frame
    world_x = -hit_p[2]
    world_y = -hit_p[1]
    if not (math.isfinite(world_x) and math.isfinite(world_y)):
        return False, 0.0, 0.0
    return True, world_x, world_y


def compute_lens_sim_st_grids(
    ls,
    cam,
    aspect,
    grid_cols,
    overscan_fraction,
    fov_reference,
    ignore_dia,
):
    """
    Trace a coarse chief-ray grid through the active Lens Sim camera and compute
    the normalized rectilinear (u_rect, v_rect) grid corresponding to distorted
    sensor coordinates (u_dist, v_dist) spanning [u_min, u_max] x [v_min, v_max].
    """
    old_cam = getattr(ls, "LensSim_Camera", None)
    ls.LensSim_Camera = cam
    try:
        focus_d = float(ls.get_focus_distance())
        if focus_d <= 0.0:
            focus_d = 10.0

        active_data = ls.get_lens_data_active(focus_d=focus_d, get_sensor_pos=True)
        lens_data = active_data["lens_data"]
        sensor_p = float(active_data["sensor_p"])
        f_stop = float(ls.get_prop("f stop"))
        sensor_width = float(ls.get_sensor_size())  # meters
        sensor_height = sensor_width / aspect

        scale_x, scale_y = _get_anamorphic_sensor_scales(ls)

        # Determine reference rectilinear half-width and half-height on the focus plane
        if fov_reference == "BLENDER_CAMERA":
            cam_sensor_w = float(cam.data.sensor_width)
            cam_lens = float(cam.data.lens)
            half_w = focus_d * (cam_sensor_w / (2.0 * cam_lens))
            half_h = half_w / aspect
        else:
            # OPTICAL_CENTER: measure paraxial magnification at 1% off-axis so center is 1:1
            eps_u = 0.01
            ok_px, wx_p, _ = _trace_single_sensor_point(
                ls, eps_u * sensor_width * scale_x, 0.0,
                sensor_p, focus_d, lens_data, f_stop, True
            )
            ok_mx, wx_m, _ = _trace_single_sensor_point(
                ls, -eps_u * sensor_width * scale_x, 0.0,
                sensor_p, focus_d, lens_data, f_stop, True
            )
            ok_py, _, wy_p = _trace_single_sensor_point(
                ls, 0.0, eps_u * sensor_height * scale_y,
                sensor_p, focus_d, lens_data, f_stop, True
            )
            ok_my, _, wy_m = _trace_single_sensor_point(
                ls, 0.0, -eps_u * sensor_height * scale_y,
                sensor_p, focus_d, lens_data, f_stop, True
            )
            if ok_px and ok_mx and abs(wx_p - wx_m) > 1e-12:
                half_w = abs(wx_p - wx_m) / (4.0 * eps_u)
            else:
                cam_sensor_w = float(cam.data.sensor_width)
                cam_lens = float(cam.data.lens)
                half_w = focus_d * (cam_sensor_w / (2.0 * cam_lens))

            if ok_py and ok_my and abs(wy_p - wy_m) > 1e-12:
                half_h = abs(wy_p - wy_m) / (4.0 * eps_u)
            else:
                half_h = half_w / aspect

        os_scale = 1.0 + overscan_fraction
        u_min = 0.5 - 0.5 * os_scale
        u_max = 0.5 + 0.5 * os_scale
        v_min = 0.5 - 0.5 * os_scale
        v_max = 0.5 + 0.5 * os_scale

        nx = max(17, int(grid_cols))
        ny = max(17, int(round(nx / aspect)))
        if ny % 2 == 0:
            ny += 1

        us = np.linspace(u_min, u_max, nx, dtype=np.float64)
        vs = np.linspace(v_min, v_max, ny, dtype=np.float64)

        u_rect = np.zeros((ny, nx), dtype=np.float64)
        v_rect = np.zeros((ny, nx), dtype=np.float64)
        valid = np.zeros((ny, nx), dtype=bool)

        inv_2hw = 1.0 / (2.0 * half_w)
        inv_2hh = 1.0 / (2.0 * half_h)

        for j, v in enumerate(vs):
            sy = (v - 0.5) * sensor_height * scale_y
            for i, u in enumerate(us):
                sx = (u - 0.5) * sensor_width * scale_x
                ok, wx, wy = _trace_single_sensor_point(
                    ls, sx, sy, sensor_p, focus_d, lens_data, f_stop, ignore_dia
                )
                if ok:
                    u_rect[j, i] = 0.5 + wx * inv_2hw
                    v_rect[j, i] = 0.5 + wy * inv_2hh
                    valid[j, i] = True

        u_rect, v_rect = fill_invalid_samples(u_rect, v_rect, valid)

        info = {
            "lens_name": ls.get_current_lens()[:-4] if hasattr(ls, "get_current_lens") else "LensSim",
            "focus_dist": focus_d,
            "sensor_width_mm": sensor_width * 1000.0,
            "valid_ratio": float(np.mean(valid)),
            "u_min": u_min,
            "u_max": u_max,
            "v_min": v_min,
            "v_max": v_max,
        }
        return u_rect, v_rect, info
    finally:
        ls.LensSim_Camera = old_cam


# ---------------------------------------------------------------------------
# 32-Bit Float OpenEXR Exporter (Zero Color-Management Transform)
# ---------------------------------------------------------------------------

def save_st_map_exr(filepath, u_channel, v_channel):
    """
    Save (u_channel, v_channel) of shape (H, W) as an uncompressed/ZIP 32-bit float
    OpenEXR image with R = S (U), G = T (V), B = 0, A = 1, strictly in Raw / Linear space.
    """
    h, w = u_channel.shape
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    rgba = np.empty((h, w, 4), dtype=np.float32)
    rgba[:, :, 0] = u_channel.astype(np.float32)
    rgba[:, :, 1] = v_channel.astype(np.float32)
    rgba[:, :, 2] = 0.0
    rgba[:, :, 3] = 1.0

    img = bpy.data.images.new(
        name="_LensSim_STMap_Tmp",
        width=w,
        height=h,
        alpha=True,
        float_buffer=True,
    )
    tmp_scene = bpy.data.scenes.new("_LensSim_STMap_Export_Scene")
    try:
        try:
            img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
        img.pixels.foreach_set(rgba.ravel())

        settings = tmp_scene.render.image_settings
        settings.file_format = "OPEN_EXR"
        settings.color_mode = "RGBA"
        settings.color_depth = "32"
        settings.exr_codec = "ZIP"
        settings.color_management = "OVERRIDE"
        settings.view_settings.view_transform = "Raw"
        settings.view_settings.look = "None"
        settings.view_settings.exposure = 0.0
        settings.view_settings.gamma = 1.0

        img.save_render(filepath=filepath, scene=tmp_scene)
    finally:
        bpy.data.images.remove(img)
        bpy.data.scenes.remove(tmp_scene)


# ---------------------------------------------------------------------------
# Properties, Operator, and Panel
# ---------------------------------------------------------------------------

class LensSimSTMapProps(bpy.types.PropertyGroup):
    output_dir: StringProperty(
        name="Output Folder",
        description="Directory where 32-bit float OpenEXR ST maps will be saved",
        default="//stmaps/",
        subtype="DIR_PATH",
    )
    export_mode: EnumProperty(
        name="Map Type",
        description="Which ST map direction to export",
        items=[
            ("DISTORT", "Distort (Backplate → Lens)", "Apply Lens Sim distortion to a rectilinear backplate in Resolve/Fusion"),
            ("UNDISTORT", "Undistort (Lens → Rectilinear)", "Remove Lens Sim distortion to flatten renders to rectilinear"),
            ("BOTH", "Both (Distort + Undistort)", "Export both Distort and Undistort 32-bit EXR ST maps"),
        ],
        default="DISTORT",
    )
    fov_reference: EnumProperty(
        name="Reference FoV",
        description="Rectilinear frame scale reference for the ST map",
        items=[
            ("OPTICAL_CENTER", "Optical Center (1:1 Paraxial)", "Zero zoom/scale shift at frame center; pure optical distortion"),
            ("BLENDER_CAMERA", "Match Blender Camera FoV", "Align rectilinear UV frame directly to Blender camera focal length & sensor width"),
        ],
        default="OPTICAL_CENTER",
    )
    resolution_mode: EnumProperty(
        name="Resolution",
        description="Output ST map resolution",
        items=[
            ("SCENE", "Match Scene Render", "Use the active scene render resolution (including %)"),
            ("HALF", "Half Scene Resolution", "Half scene width & height (faster, smooth float interpolation)"),
            ("CUSTOM", "Custom", "Specify custom ST map width and height"),
        ],
        default="SCENE",
    )
    custom_res_x: IntProperty(
        name="Width",
        default=1920,
        min=64,
        max=16384,
    )
    custom_res_y: IntProperty(
        name="Height",
        default=1080,
        min=64,
        max=16384,
    )
    overscan_percent: FloatProperty(
        name="Overscan (%)",
        description="Expand ST map canvas outward so barrel/pincushion edges never clip in Resolve/Fusion",
        default=0.0,
        min=0.0,
        max=50.0,
        subtype="PERCENTAGE",
    )
    ray_grid_density: EnumProperty(
        name="Ray Grid",
        description="Number of horizontal chief rays traced before bicubic upsampling",
        items=[
            ("65", "Fast (65 cols)", "Fastest trace (~0.1s), great for previews"),
            ("129", "Standard (129 cols)", "High accuracy (~0.3s), sub-0.001px smooth optical fit"),
            ("257", "Ultra (257 cols)", "Maximum precision (~1.0s) for extreme fisheye/anamorphic lenses"),
        ],
        default="129",
    )
    ignore_vignette_clip: BoolProperty(
        name="Extrapolate Past Mechanical Vignette",
        description="Ignore lens barrel diameter clipping during chief-ray tracing so corners stay smooth for Resolve",
        default=True,
    )
    export_animation: BoolProperty(
        name="Export Frame Range",
        description="Export a per-frame EXR sequence (for animated focus breathing or zoom pulls)",
        default=False,
    )
    last_export_info: StringProperty(
        name="Last Export",
        default="",
    )


class LENSSIM_STMAP_OT_export(bpy.types.Operator):
    bl_idname = "lens_sim_stmap.export"
    bl_label = "Export ST Map (32-bit EXR)"
    bl_description = "Trace the active Lens Sim camera optics and export 32-bit float OpenEXR ST map(s) for DaVinci Resolve / Fusion"

    def execute(self, context):
        ls = get_lens_sim_module()
        if ls is None:
            self.report({"ERROR"}, "Lens Sim add-on is not loaded or enabled.")
            return {"CANCELLED"}

        cam = get_active_lens_sim_camera(ls, context)
        if cam is None:
            self.report({"ERROR"}, "No active Lens Sim camera found in scene.")
            return {"CANCELLED"}

        props = context.scene.lens_sim_stmap_props
        scene = context.scene

        # Resolve output directory
        out_dir = bpy.path.abspath(props.output_dir)
        if not out_dir or out_dir.startswith("//"):
            out_dir = os.path.join(os.path.expanduser("~"), "Documents", "LensSim_STMaps")
        os.makedirs(out_dir, exist_ok=True)

        # Compute base resolution and aspect ratio
        if props.resolution_mode == "CUSTOM":
            base_w = props.custom_res_x
            base_h = props.custom_res_y
            pixel_aspect = 1.0
        else:
            scale = scene.render.resolution_percentage / 100.0
            base_w = max(64, int(round(scene.render.resolution_x * scale)))
            base_h = max(64, int(round(scene.render.resolution_y * scale)))
            if props.resolution_mode == "HALF":
                base_w = max(64, base_w // 2)
                base_h = max(64, base_h // 2)
            pixel_aspect = scene.render.pixel_aspect_x / max(scene.render.pixel_aspect_y, 1e-6)

        aspect = (base_w / base_h) * pixel_aspect
        overscan_frac = props.overscan_percent / 100.0
        out_w = max(64, int(round(base_w * (1.0 + overscan_frac))))
        out_h = max(64, int(round(base_h * (1.0 + overscan_frac))))
        grid_cols = int(props.ray_grid_density)

        orig_frame = scene.frame_current
        if props.export_animation:
            frames = list(range(scene.frame_start, scene.frame_end + 1))
        else:
            frames = [orig_frame]

        exported_files = []
        try:
            for frame in frames:
                if props.export_animation:
                    scene.frame_set(frame)

                u_rect_grid, v_rect_grid, info = compute_lens_sim_st_grids(
                    ls=ls,
                    cam=cam,
                    aspect=aspect,
                    grid_cols=grid_cols,
                    overscan_fraction=overscan_frac,
                    fov_reference=props.fov_reference,
                    ignore_dia=props.ignore_vignette_clip,
                )

                lens_tag = sanitize_filename(info["lens_name"])
                focus_tag = f"{info['focus_dist']:.2f}m"
                os_tag = f"_os{int(round(props.overscan_percent))}" if props.overscan_percent > 0.0 else ""
                frame_tag = f".{frame:04d}" if props.export_animation else ""

                if props.export_mode in ("DISTORT", "BOTH"):
                    u_full = bicubic_upsample(u_rect_grid, out_h, out_w)
                    v_full = bicubic_upsample(v_rect_grid, out_h, out_w)
                    fname = f"{lens_tag}_Distort_{focus_tag}_{out_w}x{out_h}{os_tag}{frame_tag}.exr"
                    fpath = os.path.join(out_dir, fname)
                    save_st_map_exr(fpath, u_full, v_full)
                    exported_files.append(fpath)

                if props.export_mode in ("UNDISTORT", "BOTH"):
                    u_dist_grid, v_dist_grid = invert_st_grid(
                        u_rect_grid,
                        v_rect_grid,
                        info["u_min"],
                        info["u_max"],
                        info["v_min"],
                        info["v_max"],
                    )
                    u_inv_full = bicubic_upsample(u_dist_grid, out_h, out_w)
                    v_inv_full = bicubic_upsample(v_dist_grid, out_h, out_w)
                    fname = f"{lens_tag}_Undistort_{focus_tag}_{out_w}x{out_h}{os_tag}{frame_tag}.exr"
                    fpath = os.path.join(out_dir, fname)
                    save_st_map_exr(fpath, u_inv_full, v_inv_full)
                    exported_files.append(fpath)
        except Exception as exc:
            self.report({"ERROR"}, f"ST Map export failed: {exc}")
            return {"CANCELLED"}
        finally:
            if props.export_animation:
                scene.frame_set(orig_frame)

        props.last_export_info = f"Saved {len(exported_files)} EXR(s) to {out_dir}"
        self.report({"INFO"}, f"Exported {len(exported_files)} ST Map EXR(s) -> {exported_files[-1]}")
        return {"FINISHED"}


class LENSSIM_STMAP_OT_open_output_dir(bpy.types.Operator):
    bl_idname = "lens_sim_stmap.open_output_dir"
    bl_label = "Open Folder"
    bl_description = "Open the ST Map output folder in Explorer"

    def execute(self, context):
        props = context.scene.lens_sim_stmap_props
        out_dir = bpy.path.abspath(props.output_dir)
        if not out_dir or out_dir.startswith("//"):
            out_dir = os.path.join(os.path.expanduser("~"), "Documents", "LensSim_STMaps")
        os.makedirs(out_dir, exist_ok=True)
        bpy.ops.wm.path_open(filepath=out_dir)
        return {"FINISHED"}


class VIEW3D_PT_LensSim_STMapExport(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_LensSim_STMapExport"
    bl_label = "ST Map Export (Resolve / Fusion)"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Lens Sim"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.lens_sim_stmap_props
        ls = get_lens_sim_module()

        if ls is None:
            box = layout.box()
            box.label(text="Lens Sim add-on not detected.", icon="ERROR")
            return

        cam = get_active_lens_sim_camera(ls, context)
        if cam is None:
            box = layout.box()
            box.label(text="Create or select a Lens Sim camera.", icon="CAMERA_DATA")
            return

        box = layout.box()
        lens_name = ls.get_current_lens()[:-4] if hasattr(ls, "get_current_lens") else "Active Lens"
        box.label(text=f"Lens: {lens_name}", icon="CAMERA_DATA")

        col = layout.column(align=True)
        col.prop(props, "export_mode")
        col.prop(props, "fov_reference")
        col.prop(props, "resolution_mode")
        if props.resolution_mode == "CUSTOM":
            row = col.row(align=True)
            row.prop(props, "custom_res_x")
            row.prop(props, "custom_res_y")

        col.separator()
        col.prop(props, "overscan_percent")
        col.prop(props, "ray_grid_density")
        col.prop(props, "ignore_vignette_clip")
        col.prop(props, "export_animation")

        col.separator()
        row = col.row(align=True)
        row.prop(props, "output_dir", text="")
        row.operator("lens_sim_stmap.open_output_dir", text="", icon="FILE_FOLDER")

        col.separator()
        row = col.row()
        row.scale_y = 1.4
        row.operator("lens_sim_stmap.export", icon="EXPORT")

        if props.last_export_info:
            sub = layout.box()
            sub.label(text=props.last_export_info, icon="CHECKMARK")


CLASSES = (
    LensSimSTMapProps,
    LENSSIM_STMAP_OT_export,
    LENSSIM_STMAP_OT_open_output_dir,
    VIEW3D_PT_LensSim_STMapExport,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.lens_sim_stmap_props = PointerProperty(type=LensSimSTMapProps)


def unregister():
    if hasattr(bpy.types.Scene, "lens_sim_stmap_props"):
        del bpy.types.Scene.lens_sim_stmap_props
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
