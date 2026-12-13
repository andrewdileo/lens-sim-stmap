# Lens Sim ST Map Exporter

A lightweight companion extension for **Blender 4.5+ / 5.x** that exports **32-bit float OpenEXR Distort & Undistort ST Maps** directly from an active **[Lens Sim](https://superhivemarket.com/products/lens-sim)** camera — ready for **DaVinci Resolve / Fusion**, **Nuke**, and other compositors.

> **Requires [Lens Sim](https://superhivemarket.com/products/lens-sim)** by **Håvard Krutå Dalen**. This is an independent companion extension that hooks into Lens Sim's optical ray-tracer at runtime without modifying Lens Sim's files, so it stays intact across Lens Sim updates.

---

## Features

- **Direct Optical Ray-Tracing (No Cycles Render Needed):** Traces a chief-ray grid directly through your active Lens Sim camera's live optical stack (spherical, aspheric, cylindrical/anamorphic, zoom groups, focus distance, sensor size, and unsqueeze settings) using Lens Sim's own `lens_trace` engine.
- **Distort & Undistort 32-bit Float OpenEXR:**
  - **Distort (Backplate → Lens):** Warps a clean/rectilinear backplate in DaVinci Resolve Fusion or Nuke to match your Lens Sim CG render.
  - **Undistort (Lens → Rectilinear):** Flattens Lens Sim renders back to rectilinear using damped 2D Newton-Raphson inversion (~0.0001 px interior round-trip accuracy).
  - **Both:** Exports both maps in one click.
- **Zero Color-Management Shift:** Forces `Raw` view transform and 32-bit float ZIP-compressed OpenEXR (`R = S/U`, `G = T/V`, `B = 0`, `A = 1`, standard half-pixel center convention).
- **Overscan Support:** Expand the ST map canvas outward (0–50%) so heavy barrel/pincushion edges never clip in compositing.
- **Focus Breathing & Zoom Animation:** Optional frame-range export writes a numbered EXR sequence across `frame_start..frame_end`.

---

## Installation

### Option A — Install as a Blender Extension (Recommended)
1. Download the latest `lens_sim_stmap.zip` from the [Releases](https://github.com/andrewdileo/lens-sim-stmap/releases) page (or zip the repository root containing `blender_manifest.toml` and `__init__.py`).
2. In Blender, go to **Edit → Preferences → Get Extensions** (or **Add-ons**), click the **⌄** menu in the top-right, and choose **Install from Disk...**.
3. Select the `.zip` file and enable **Lens Sim ST Map Exporter**.

### Option B — Manual Local Install
Copy this folder (`blender_manifest.toml` and `__init__.py`) into your Blender user extensions directory:
- **Windows:** `%APPDATA%\Blender Foundation\Blender\<version>\extensions\user_default\lens_sim_stmap\`
- **macOS:** `~/Library/Application Support/Blender/<version>/extensions/user_default/lens_sim_stmap/`
- **Linux:** `~/.config/blender/<version>/extensions/user_default/lens_sim_stmap/`

Then enable **Lens Sim ST Map Exporter** in **Edit → Preferences → Add-ons**.

---

## Usage in Blender

1. Create or select a **Lens Sim** camera in your scene.
2. Open the **3D Viewport Sidebar (`N`) → Lens Sim** tab and expand **ST Map Export (Resolve / Fusion)**.
3. Configure your export settings:
   - **Map Type:**
     - `Distort (Backplate → Lens)` — apply Lens Sim distortion to clean backplate footage.
     - `Undistort (Lens → Rectilinear)` — remove Lens Sim distortion from CG renders.
     - `Both` — export both `.exr` files.
   - **Reference FoV:**
     - `Optical Center (1:1 Paraxial)` — pure optical distortion with zero scale shift at the center of frame.
     - `Match Blender Camera FoV` — aligns the rectilinear UV frame directly to `cam.data.lens` & `cam.data.sensor_width` (ideal for tracked matchmove plates).
   - **Resolution:** Match Scene Render, Half Scene Resolution, or Custom.
   - **Overscan (%):** Adds edge padding around the active `0..1` UV frame.
   - **Ray Grid:** `Fast (65 cols)`, `Standard (129 cols)`, or `Ultra (257 cols)` chief-ray grid before Catmull-Rom bicubic upsampling.
   - **Extrapolate Past Mechanical Vignette:** Smoothly extrapolates corners beyond the lens barrel clear diameter so Fusion/Nuke don't get black corner dropouts.
   - **Export Frame Range:** Exports a per-frame EXR sequence (`<name>.0001.exr`, etc.) for animated focus pulls or zooms.
4. Choose an **Output Folder** and click **Export ST Map (32-bit EXR)**.

---

## Using the ST Map in DaVinci Resolve / Fusion

1. Load your exported **32-bit float `.exr`** ST map into Fusion (`Loader` or `MediaIn`).
   - Verify no gamut/gamma color transform is applied to the ST map (it must remain raw linear float data).
2. Add a **Texture** node (or a Reactor **STMap** Fuse/macro):
   - Connect your **rectilinear backplate** to the **Texture** input (green / foreground) or image input.
   - Connect the **Distort ST Map EXR** to the **Input** (yellow / UV) input.
   - Ensure the UV channels map **Red → U (X)** and **Green → V (Y)**.
3. Composite your **Lens Sim CG render** over the newly distorted backplate — both now share the exact same ray-traced optical distortion.

*(In **Nuke**, simply wire your backplate into `src` and the 32-bit EXR into `stmap` on a standard `STMap` node with `UV channels = rgb`.)*

---

## How It Works

1. Reads the active Lens Sim camera's optical prescription (`lens_data`, `sensor_p`, `focus_dist`, `sensor_size`, `f_stop`, and anamorphic unsqueeze factors) directly from the loaded `lens_sim` module.
2. Traces a `(ny, nx)` grid of chief rays backward from the sensor through all glass surfaces via `lens_sim.lens_trace` + `lens_sim.apply_ray_guiding` and intersects them with the focus plane.
3. Upsamples the smooth warp field to full resolution using pure-NumPy **Catmull-Rom bicubic interpolation** on half-pixel centers `(i + 0.5) / N`.
4. For **Undistort** maps, inverts the forward warp field using 12 iterations of damped 2D Newton-Raphson with finite-difference Jacobians.
5. Writes a Raw 32-bit float OpenEXR via Blender's native `bpy.data.images` pipeline (zero external pip dependencies).

---

## Credits & Attribution

- **[Lens Sim](https://superhivemarket.com/products/lens-sim)** is created and maintained by **Håvard Krutå Dalen**. All optical lens prescriptions, ray-tracing routines, and OSL camera simulation belong to Lens Sim — please support the creator and grab Lens Sim on [Superhive Market](https://superhivemarket.com/products/lens-sim).
- **Lens Sim ST Map Exporter** is an independent, community-built companion extension licensed under **GPL-3.0-or-later**.

---

## License

GNU General Public License v3.0 or later ([LICENSE](LICENSE)).
