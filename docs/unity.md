# GRADIENT as a Unity backend

GRADIENT runs as a local server with an HTTP API, so a game engine can use it the way it uses any tool: send a request, get files back. This page shows how a Unity project, and the Texture Map Generator package (`com.local.texturemapgen`) in particular, can use GRADIENT for what the package can't do inside the editor: rendering textures with diffusion models, the larger PBR networks and Marigold, depth from Depth Anything 3 on the GPU, and server-side relighting.

## What runs where

| In Unity (the package) | On GRADIENT (the server) |
|---|---|
| Classical filters, the small `pbr_net` in Sentis, the relit preview, packing maps for Built-in, URP and HDRP, the Eryxian pack | Text-to-image and image-to-image with SD, SDXL, FLUX, Qwen-Image and the rest; seamless textures (*Tiling*) |
| Depth Anything 3 through its own Python setup (`Tools~/da3`) | `pbr_net m` (the larger network), Marigold normals and materials, Depth Anything 3 installed from the Models tab |
| Import settings, materials, scenes | The Lab: the Explorer (fix a detail, redraw a region, pan, zoom out, turn the view), Refocus, Auto fix |

The map files GRADIENT writes use the generator's names (`<texture>_normal.png`, `_height`, `_ao`, `_albedo`, `_curvature`, `_glow`, `_roughness`, `_metallic`, the packs `_metallic_smoothness`, `_mask_map`, `_orm`, and `_maps.json`), so a set dropped next to a texture is what the package would have made, and its preview and packers read it.

## Run the server

```
gradient serve            # http://127.0.0.1:8000, the web UI and /api/v1
```

The API is local by default; nothing needs to be exposed. The interactive reference is at `http://127.0.0.1:8000/docs`; [api.md](api.md) describes every endpoint.

## The calls a Unity tool needs

1. **Models**: `GET /api/v1/system/models/diffusion` → names for `model_id`. Recommended sizes per family: `GET /api/v1/system/resolutions`.
2. **A texture**: `POST /api/v1/generate/text-to-image` with `model_id`, `prompt`, `negative_prompt`, `width`, `height`, `num_inference_steps`, `guidance_scale`, `seed` (null = random) and `tiling` (`xy` for a texture that repeats both ways). It waits in GRADIENT's queue like any render and returns `images[0].image_base64` (PNG with its settings) and the `seed`.
3. **Maps**: `POST /api/v1/pbr/maps` with `image_base64` (or the `output_id` of a GRADIENT render), `name` (the texture's file name without extension: the map files are named after it), `method` (`hybrid` default, `network`, `classical`, or `marigold` when Marigold is installed) and `seamless` (`auto` follows the render's tiling). It returns the set's `set_id` and its `maps` (`kind`, `file`, `color`: sRGB colour or linear data) and `sidecar`.
4. **Files**: `GET /api/v1/pbr/maps/{set_id}/files/{file}` for each map, or `GET /api/v1/pbr/maps/{set_id}/zip` for all of them.
5. **A relit preview** (optional): `POST /api/v1/pbr/relight` with the `set_id` and a `preset` (`GET /api/v1/pbr/relight/presets`) or your own lights: the same lighting as GRADIENT's lit preview, lamps wrapping across seamless edges.

Long work (renders, maps of big images) can also be queued without waiting: `POST /api/v1/queue` returns a job id; `GET /api/v1/queue/{id}` gives its status and result, and `GET /api/v1/queue/events` streams updates.

## A sample editor script

[`integrations/unity/GradientBackend.cs`](../integrations/unity/GradientBackend.cs) (Unity 6000.0+, editor only, no dependencies) adds:

- **Window → GRADIENT Backend**: the server address, a model, prompt, size, steps, CFG, seed and *Seamless*; **Render on GRADIENT** saves the texture into the project and, with *Make PBR maps*, the map set next to it, the normal map imported as a normal map and the data maps as linear.
- **Assets → Texture Maps → Generate Maps on GRADIENT**: maps for the selected textures, made on the server (*hybrid*), saved next to each.

Copy it into an `Editor` folder (or next to the package's editor scripts: it uses the `TextureMapGen.Gradient` namespace) and start `gradient serve`. It uses `UnityWebRequest` and `JsonUtility` only, so it is also a compact reference for writing your own calls. It is a sample, not part of the package: it has not been tested inside Unity here, so treat a first run as a test.

## Where it could go next

- A **"GRADIENT server" source** in the package's window, next to Sentis and the DA3 Python setup: the same settings, the maps made on the server when it is running.
- **Depth from GRADIENT** for the scene-depth pack: the Explorer's Refocus already returns Depth Anything's nearness (`depth_base64`); a plain depth endpoint would serve the package's *Scene Depth* pack without its own Python.
- **Round trips from the Lab**: a texture fixed in the Explorer (a seam shifted to the middle and redrawn, a detail zoomed and pasted back) saved straight into the project.
