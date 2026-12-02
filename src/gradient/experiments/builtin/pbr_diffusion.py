# src/gradient/experiments/builtin/pbr_diffusion.py
"""PBR maps × diffusion: does the model keep a new light natural, and what do the maps add?

For one picture (rendered from the prompt, or a gallery image by its id) it makes the PBR map
set and relights it with each light preset. Each relit image is then made natural by the model
in two ways: image-to-image at each strength, and the Explorer with the structure kept,
branching from each start. Measured per result: how much of the new light survives (light
kept: 1 = all of it, 0 = undone), how much the picture's structure stayed (edge correlation
with the picture), new fine detail, and the change. With the height map as depth it also
refocuses the relit image (near = high) and turns the view a few degrees, the uncovered part
redrawn by the model (its own inpaint pipeline, or the inpainting model you name), with the
seam score. Writes report.md, results.csv, summary.json and a sheet per preset.
"""

from __future__ import annotations

import base64
import csv
import io

import numpy as np
from PIL import Image

PARAMETERS = {
    "model": {"type": "model", "label": "Model", "required": True},
    "prompt": {
        "type": "text",
        "label": "Prompt",
        "default": "weathered stone wall with moss and cracks, texture, even daylight",
        "help": "Renders the picture; also guides the model's harmonizing",
    },
    "output_id": {
        "type": "int",
        "label": "Or a gallery image (id)",
        "default": 0,
        "min": 0,
        "help": "0 = render the prompt",
    },
    "size": {"type": "int", "label": "Size (px, square)", "default": 512, "min": 80, "max": 2048},
    "steps": {"type": "int", "label": "Steps", "default": 25, "min": 1, "max": 150},
    "guidance": {"type": "float", "label": "CFG", "default": 6.0, "min": 0, "max": 30},
    "seed": {"type": "int", "label": "Seed", "default": 7, "min": 0},
    "presets": {
        "type": "lines",
        "label": "Light presets (one per line)",
        "default": ["Warm key, cool rim", "Red and blue gels", "Top light"],
        "help": "One sun (default), Warm key, cool rim, Three-point, Top light, Red and blue gels",
    },
    "base": {
        "type": "choice",
        "label": "Light",
        "options": ["picture", "albedo"],
        "default": "picture",
        "help": "The picture itself (keeps its colours) or the de-lit albedo",
    },
    "method": {
        "type": "choice",
        "label": "Maps",
        "options": ["hybrid", "network", "classical"],
        "default": "hybrid",
    },
    "strengths": {
        "type": "floats",
        "label": "Image-to-image strengths",
        "default": [0.25, 0.4, 0.55],
        "min": 0.05,
        "max": 1,
    },
    "starts": {
        "type": "floats",
        "label": "Explorer starts (share of the steps)",
        "default": [0.3, 0.5],
        "min": 0,
        "max": 0.95,
        "help": "Branches from there with the structure kept",
    },
    "keep": {
        "type": "choice",
        "label": "Explorer: structure kept",
        "options": ["2", "4", "8"],
        "default": "4",
        "help": "Blocks of about 16, 32, 64 px stay the relit image's",
    },
    "refocus": {"type": "bool", "label": "Refocus by the height map", "default": True},
    "turns": {
        "type": "floats",
        "label": "Turn the view (degrees)",
        "default": [-4, 4],
        "min": -20,
        "max": 20,
        "help": "Empty: no turns",
    },
    "redraw_model": {
        "type": "text",
        "label": "Redraw turns with (model)",
        "default": "",
        "help": "An inpainting model; empty: the model's own inpaint pipeline",
    },
}


# --------------------------------------------------------------------------- measures
def _png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _img(b64: str) -> Image.Image:
    data = b64.split(",", 1)[1] if b64.startswith("data:") else b64
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def _lum(img: Image.Image, size: tuple[int, int], low: int | None = None) -> np.ndarray:
    a = np.asarray(img.convert("L").resize(size, Image.Resampling.LANCZOS), np.float32)
    if low:  # the light: brightness at 1/low of the size
        small = Image.fromarray(a).resize(
            (max(1, size[0] // low), max(1, size[1] // low)), Image.Resampling.BOX
        )
        a = np.asarray(small, np.float32)
    return a


def light_kept(picture: Image.Image, relit: Image.Image, result: Image.Image) -> float:
    """How much of the relight's broad brightness change the result keeps (regression slope
    of the result's change on the relight's, at 1/16 of the size): 1 all, 0 undone."""
    size = picture.size
    p, r, x = (_lum(im, size, 16) for im in (picture, relit, result))
    d_light, d_result = r - p, x - p
    denom = float((d_light**2).sum())
    return round(float((d_result * d_light).sum()) / denom, 3) if denom > 1e-6 else float("nan")


def _edges(img: Image.Image, size) -> np.ndarray:
    a = _lum(img, size)
    gx = np.abs(np.diff(a, axis=1))[:-1]
    gy = np.abs(np.diff(a, axis=0))[:, :-1]
    return (gx + gy).ravel()


def structure(picture: Image.Image, result: Image.Image) -> float:
    """Edge correlation with the picture: 1 = the same structure."""
    a, b = _edges(picture, picture.size), _edges(result, picture.size)
    a, b = a - a.mean(), b - b.mean()
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return round(float((a * b).sum()) / n, 3) if n > 1e-9 else float("nan")


def detail(ref: Image.Image, result: Image.Image) -> float:
    """Fine detail (Laplacian std) of the result over the relit image's."""

    def lap(img):
        a = _lum(img, ref.size)
        return float(
            (4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]).std()
        )

    return round(lap(result) / max(lap(ref), 2.0), 3)


def change(a: Image.Image, b: Image.Image) -> float:
    pa = np.asarray(a.convert("RGB"), np.float32)
    pb = np.asarray(b.convert("RGB").resize(a.size), np.float32)
    return round(float(np.abs(pa - pb).mean()), 2)


# --------------------------------------------------------------------------- the run
def run(
    ctx,
    model,
    prompt,
    output_id,
    size,
    steps,
    guidance,
    seed,
    presets,
    base,
    method,
    strengths,
    starts,
    keep,
    refocus,
    turns,
    redraw_model,
):
    from gradient.experiments.toolkit import md_table, sheet

    c = ctx.client
    request = {
        "model_id": model,
        "prompt": prompt,
        "width": size,
        "height": size,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "seed": seed,
    }
    if output_id:
        picture = Image.open(io.BytesIO(c.image(output_id))).convert("RGB")
        source_id = output_id
        ctx.log(f"Picture: gallery image {output_id}")
    else:
        r = ctx.render(**request)
        picture, source_id = r["image"], r["output_id"]
        ctx.log(f"Rendered the picture (output {source_id})")
    request.update(width=picture.width, height=picture.height)
    maps = c.post("/pbr/maps", {"output_id": source_id, "method": method, "name": "experiment"})
    ctx.log(f"Map set {maps['set_id']} ({maps['method']}, {maps.get('model') or 'no network'})")
    height_file = next((m["file"] for m in maps["maps"] if m["kind"] == "height"), None)
    height_b64 = None
    if height_file:
        raw = c.request("GET", f"/pbr/maps/{maps['set_id']}/files/{height_file}", raw=True)
        height_b64 = base64.b64encode(raw).decode()
    picture_b64 = _png(picture)

    per_preset = len(strengths) + len(starts) + (1 if refocus else 0) + len(turns)
    total, done = len(presets) * per_preset, 0
    rows: list[dict] = []
    sheets = []
    for p_i, preset in enumerate(presets, 1):
        lit = c.post(
            "/pbr/relight",
            {
                "set_id": maps["set_id"],
                "base": base,
                "picture_base64": picture_b64,
                "preset": preset,
            },
        )
        relit = _img(lit["image_base64"])
        relit = relit.resize(picture.size) if relit.size != picture.size else relit
        relit_b64 = _png(relit)
        cells = [("picture", picture), ("relit", relit)]

        def measure(
            kind: str,
            setting: str,
            img: Image.Image,
            extra: dict | None = None,
            preset: str = preset,
            relit: Image.Image = relit,
        ):
            row = {
                "preset": preset,
                "kind": kind,
                "setting": setting,
                "light_kept": light_kept(picture, relit, img),
                "structure": structure(picture, img),
                "detail": detail(relit, img),
                "change": change(relit, img),
                **(extra or {}),
            }
            rows.append(row)
            return row

        measure("relit", "", relit)
        for s in strengths:
            out = c.post(
                "/generate/image-to-image",
                {**request, "image_base64": relit_b64, "strength": s, "num_outputs": 1},
            )
            img = _img(out["images"][0]["image_base64"])
            row = measure("img2img", f"{s:g}", img)
            cells.append((f"i2i {s:g} · light {row['light_kept']}", img))
            done += 1
            ctx.progress(done, total, f"{preset}: image-to-image {s:g}")
        for st in starts:
            k = min(steps - 1, round(steps * st))
            out = c.lab(
                "explore/branches",
                {
                    "base_request": request,
                    "source_image_base64": relit_b64,
                    "step": k,
                    "branches": [{"kind": "seed"}],
                    "lock_low": int(keep),
                },
            )
            img = _img(out["branches"][0]["image_base64"])
            row = measure("explorer", f"from {st:g} · keep {keep}", img)
            cells.append((f"explore {st:g} · light {row['light_kept']}", img))
            done += 1
            ctx.progress(done, total, f"{preset}: Explorer from {st:g}")
        if refocus and height_b64:
            out = c.lab(
                "fix/refocus",
                {
                    "image_base64": relit_b64,
                    "depth_base64": height_b64,
                    "depth_label": "height map",
                    "focus": 1.0,
                    "aperture": 12,
                },
            )
            img = _img(out["image_base64"])
            measure("refocus", "near (high) in focus", img)
            cells.append(("refocus by height", img))
            done += 1
            ctx.progress(done, total, f"{preset}: refocus")
        for deg in turns if height_b64 else []:
            view = c.lab(
                "fix/orbit",
                {
                    "image_base64": relit_b64,
                    "depth_base64": height_b64,
                    "depth_label": "height map",
                    "yaw": deg,
                },
            )
            if view["holes"] <= 0:  # nothing was hidden at this angle
                img, seam = _img(view["image_base64"]), None
            else:
                drawn = c.lab(
                    "fix/redraw",
                    {
                        "image_base64": view["image_base64"],
                        "mask_base64": view["mask_base64"],
                        "model_id": redraw_model.strip() or model,
                        "prompt": prompt,
                        "candidates": 1,
                        "seed": seed,
                        "steps": steps,
                        "size": max(picture.size),
                    },
                )
                branch = drawn["branches"][0]
                img, seam = _img(branch["image_base64"]), branch["seam"]
            measure(
                "turn",
                f"{deg:+g}°",
                img,
                {"holes": view["holes"], "seam": seam, "max_shift": view["max_shift"]},
            )
            cells.append((f"turn {deg:+g}° · seam {seam}", img))
            done += 1
            ctx.progress(done, total, f"{preset}: turn {deg:+g}°")
        sheets.append((preset, cells))
        ctx.save(f"sheet-{p_i}.png", sheet([(preset, cells)], cell=200))

    # ------------------------------------------------------------------ report
    fields = [
        "preset",
        "kind",
        "setting",
        "light_kept",
        "structure",
        "detail",
        "change",
        "holes",
        "seam",
        "max_shift",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    ctx.save("results.csv", buf.getvalue())

    def mean(kind: str, key: str, setting: str | None = None) -> float | None:
        vals = [
            r[key]
            for r in rows
            if r["kind"] == kind
            and (setting is None or r["setting"] == setting)
            and r.get(key) == r.get(key)
        ]
        vals = [v for v in vals if isinstance(v, (int, float)) and v == v]
        return round(float(np.mean(vals)), 3) if vals else None

    methods = [("img2img", f"{s:g}") for s in strengths] + [
        ("explorer", f"from {st:g} · keep {keep}") for st in starts
    ]
    table = [
        (
            kind,
            setting,
            mean(kind, "light_kept", setting),
            mean(kind, "structure", setting),
            mean(kind, "detail", setting),
            mean(kind, "change", setting),
        )
        for kind, setting in methods
    ]
    natural = [t for t in table if t[3] is not None and t[3] >= 0.8 and t[2] is not None]
    best = max(natural, key=lambda t: t[2]) if natural else None
    summary = {
        "set_id": maps["set_id"],
        "source_output_id": source_id,
        "methods": [
            dict(
                zip(
                    ["kind", "setting", "light_kept", "structure", "detail", "change"],
                    t,
                    strict=True,
                )
            )
            for t in table
        ],
        "best": dict(zip(["kind", "setting", "light_kept", "structure"], best[:4], strict=True))
        if best
        else None,
        "refocus": {"structure": mean("refocus", "structure")} if refocus and height_b64 else None,
        "turns": {"seam": mean("turn", "seam"), "holes": mean("turn", "holes")}
        if turns and height_b64
        else None,
    }
    ctx.save("summary.json", summary)
    lines = [
        "# PBR maps × diffusion",
        "",
        f"Model **{model}**, {picture.width}×{picture.height}, {steps} steps, CFG {guidance:g}, seed {seed}. "
        f"Maps: {maps['method']} ({maps.get('model') or 'no network'}). Light: the {base}, presets: {', '.join(presets)}.",
        "",
        "**Light kept**: how much of the relight's broad brightness change survives (1 = all, 0 = undone). "
        "**Structure**: edge correlation with the picture (1 = the same). **Detail**: fine detail over the relit "
        "image's. **Change**: mean difference from the relit image (levels).",
        "",
        "## Making the light natural (mean over the presets)",
        "",
        md_table(["method", "setting", "light kept", "structure", "detail", "change"], table),
        "",
    ]
    if best:
        lines.append(
            f"Most light kept with the structure at 0.8 or more: **{best[0]} {best[1]}** (light kept {best[2]}, structure {best[3]})."
        )
    else:
        lines.append("No method kept the structure at 0.8 or more.")
    if summary["refocus"]:
        lines += [
            "",
            f"Refocus by the height map (near = high): structure {summary['refocus']['structure']}.",
        ]
    if summary["turns"]:
        lines += [
            "",
            f"Turning the view by the height map ({', '.join(f'{t:+g}°' for t in turns)}): uncovered share "
            f"{summary['turns']['holes']}, seam after the redraw {summary['turns']['seam']} (about 1 = invisible).",
        ]
    if not height_b64:
        lines += ["", "The set has no height map: no refocus or turns."]
    lines += [
        "",
        "Sheets: " + ", ".join(f"sheet-{i}.png ({p})" for i, (p, _) in enumerate(sheets, 1)),
        "",
    ]
    ctx.save("report.md", "\n".join(lines))
    ctx.log("Done")
    return summary
