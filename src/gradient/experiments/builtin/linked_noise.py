# src/gradient/experiments/builtin/linked_noise.py
"""Linked small renders: do small renders preview the full-size render of the same seed?

For each prompt and seed: the full render, then small renders at 1/2, 1/4, 1/8… of its size
whose starting noise is the full render's noise averaged down (linked noise), and, as a
control, ordinary small renders of the same seed. Each small render is compared with every
full render of its prompt, by layout (16×16 brightness correlation), colour layout (4×4 mean
colours) and, with a vision model installed, DINO. A small render "finds its seed" when its
own full render is the most similar one; chance is 1 / seeds. Writes report.md, results.csv,
summary.json and a contact sheet per prompt into the experiment.
"""

from __future__ import annotations

import csv
import io
import json
import math

import numpy as np
from PIL import Image, ImageDraw

PARAMETERS = {
    "model": {"type": "model", "label": "Model", "required": True},
    "prompts": {
        "type": "lines",
        "label": "Prompts (one per line)",
        "default": [
            "a portrait of an old fisherman, soft window light",
            "a red lighthouse on a rocky coast at sunset",
            "a bowl of fruit on a wooden table, still life",
            "a city street at night in the rain, neon signs",
        ],
    },
    "seeds": {"type": "int", "label": "Seeds per prompt", "default": 12, "min": 2, "max": 200},
    "first_seed": {"type": "int", "label": "First seed", "default": 1000, "min": 0},
    "size": {
        "type": "int",
        "label": "Full size (px, square)",
        "default": 1024,
        "min": 64,
        "max": 2048,
        "help": "The model's own size: 512 for SD 1.5, 1024 for SDXL and FLUX",
    },
    "factors": {
        "type": "ints",
        "label": "Factors",
        "default": [2, 4, 8],
        "min": 2,
        "max": 16,
        "help": "Small renders at size / factor",
    },
    "steps": {"type": "int", "label": "Steps", "default": 28, "min": 1, "max": 150},
    "guidance": {"type": "float", "label": "CFG", "default": 5.0, "min": 0, "max": 30},
    "negative_prompt": {"type": "text", "label": "Negative prompt", "default": ""},
    "plain": {
        "type": "bool",
        "label": "Also ordinary small renders (control)",
        "default": True,
    },
}

GRID = 16  # layout: brightness on a 16×16 grid
COLOUR_GRID = 4


def _features(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    gray = np.asarray(img.convert("L").resize((GRID, GRID), Image.Resampling.BOX), np.float32)
    z = gray.ravel() - gray.mean()
    z = z / (np.linalg.norm(z) or 1.0)
    colour = np.asarray(
        img.convert("RGB").resize((COLOUR_GRID, COLOUR_GRID), Image.Resampling.BOX), np.float32
    )
    return z, colour


def _layout(a, b) -> float:
    return float(np.dot(a[0], b[0]))  # Pearson correlation of the brightness grids


def _colour(a, b) -> float:
    return float(np.abs(a[1] - b[1]).mean())  # mean colour difference, 0–255


def _stats(own: list[float], others: list[float], found: list[bool]) -> dict:
    return {
        "own_mean": float(np.mean(own)),
        "own_sd": float(np.std(own)),
        "others_mean": float(np.mean(others)) if others else math.nan,
        "found": float(np.mean(found)),
        "n": len(own),
    }


def _sheet(rows: list[list[tuple[str, Image.Image]]], cell: int = 128) -> Image.Image:
    cols = max(len(r) for r in rows)
    label_h = 16
    sheet = Image.new("RGB", (cols * cell, len(rows) * (cell + label_h)), (24, 24, 27))
    draw = ImageDraw.Draw(sheet)
    for r, row in enumerate(rows):
        y = r * (cell + label_h)
        for c, (label, img) in enumerate(row):
            scale = (cell - 4) / max(img.size)  # small renders scaled up to compare
            size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
            thumb = img.resize(
                size, Image.Resampling.NEAREST if scale > 1 else Image.Resampling.LANCZOS
            )
            sheet.paste(thumb, (c * cell + (cell - thumb.width) // 2, y + label_h))
            draw.text((c * cell + 4, y + 2), label, fill=(230, 230, 230))
    return sheet


def run(
    ctx, model, prompts, seeds, first_seed, size, factors, steps, guidance, negative_prompt, plain
):
    factors = sorted({f for f in factors if f > 1})
    usable = []
    for f in factors:
        small = size // f
        if size % f or small % 8 or small < 16:
            ctx.log(f"Factor {f} skipped: {size}/{f} isn't a whole multiple of 8 px")
            continue
        if small % 16:
            ctx.log(
                f"Factor {f}: {small} px isn't a multiple of 16; FLUX-type models may not link exactly"
            )
        usable.append(f)
    if not usable:
        raise ValueError("No usable factor for this size")
    kinds = ["linked", "plain"] if plain else ["linked"]
    total = len(prompts) * seeds * (1 + len(usable) * len(kinds))
    ctx.log(
        f"Linked-noise test: {len(prompts)} prompts × {seeds} seeds, full {size} px, "
        f"factors {usable}, {total} renders",
        model=model,
    )
    base = {
        "model_id": model,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "negative_prompt": negative_prompt or None,
    }
    done = 0
    rows_csv: list[dict] = []
    summary: dict = {"model": model, "size": size, "seeds": seeds, "factors": usable, "prompts": []}
    pooled: dict[tuple[str, int], dict[str, list]] = {}

    for pi, prompt in enumerate(prompts):
        full: list[dict] = []
        small: dict[tuple[str, int], list[dict]] = {(k, f): [] for k in kinds for f in usable}
        for si in range(seeds):
            seed = first_seed + si
            r = ctx.render(**base, prompt=prompt, seed=seed, width=size, height=size)
            full.append(r)
            done += 1
            for f in usable:
                for kind in kinds:
                    extra = {"linked_noise": f} if kind == "linked" else {}
                    s = ctx.render(
                        **base, prompt=prompt, seed=seed, width=size // f, height=size // f, **extra
                    )
                    small[(kind, f)].append(s)
                    done += 1
            ctx.progress(done, total, f"prompt {pi + 1}, seed {seed}")

        # DINO (if a vision model is installed): one call per prompt
        dino = None
        try:
            ids = [r["output_id"] for r in full] + [
                s["output_id"] for key in small for s in small[key]
            ]
            vectors = np.asarray(ctx.client.embed(output_ids=ids)["image_embeddings"], np.float32)
            dino = {"full": vectors[: len(full)]}
            at = len(full)
            for key in small:
                dino[key] = vectors[at : at + len(small[key])]
                at += len(small[key])
        except Exception as e:
            if pi == 0:
                ctx.log(
                    f"No DINO comparison ({str(e).splitlines()[0][:120]}); layout and colour only"
                )

        full_f = [_features(r["image"]) for r in full]
        prompt_summary = {"prompt": prompt, "results": []}
        for (kind, f), items in small.items():
            own_l, others_l, found_l, own_c, found_c, own_d, found_d = [], [], [], [], [], [], []
            for i, s in enumerate(items):
                feat = _features(s["image"])
                lay = [_layout(feat, fu) for fu in full_f]
                col = [_colour(feat, fu) for fu in full_f]
                row = {
                    "prompt_index": pi + 1,
                    "prompt": prompt,
                    "seed": full[i]["seed"],
                    "factor": f,
                    "kind": kind,
                    "small_size": size // f,
                    "layout_own": round(lay[i], 4),
                    "layout_others_mean": round(float(np.mean(np.delete(lay, i))), 4),
                    "layout_rank": int(1 + sum(v > lay[i] for v in lay)),
                    "colour_own": round(col[i], 2),
                    "colour_others_mean": round(float(np.mean(np.delete(col, i))), 2),
                    "colour_rank": int(1 + sum(v < col[i] for v in col)),
                    "dino_own": "",
                    "dino_rank": "",
                    "output_id": s["output_id"],
                    "full_output_id": full[i]["output_id"],
                }
                own_l.append(lay[i])
                others_l.extend(np.delete(lay, i).tolist())
                found_l.append(row["layout_rank"] == 1)
                own_c.append(col[i])
                found_c.append(row["colour_rank"] == 1)
                if dino is not None:
                    sims = dino["full"] @ dino[(kind, f)][i]
                    row["dino_own"] = round(float(sims[i]), 4)
                    row["dino_rank"] = int(1 + (sims > sims[i]).sum())
                    own_d.append(float(sims[i]))
                    found_d.append(row["dino_rank"] == 1)
                rows_csv.append(row)
            result = {
                "kind": kind,
                "factor": f,
                "layout": _stats(own_l, others_l, found_l),
                "colour_found": float(np.mean(found_c)),
                "dino_found": float(np.mean(found_d)) if found_d else None,
                "dino_own_mean": float(np.mean(own_d)) if own_d else None,
            }
            prompt_summary["results"].append(result)
            agg = pooled.setdefault(
                (kind, f), {"own": [], "others": [], "found": [], "cf": [], "df": []}
            )
            agg["own"] += own_l
            agg["others"] += others_l
            agg["found"] += found_l
            agg["cf"] += found_c
            agg["df"] += found_d
        summary["prompts"].append(prompt_summary)

        # contact sheet: up to 8 seeds, full | linked ×f… | plain ×f…
        sheet_rows = []
        for i in range(min(seeds, 8)):
            row = [(f"seed {full[i]['seed']}", full[i]["image"])]
            for kind in kinds:
                for f in usable:
                    row.append((f"{kind} /{f}", small[(kind, f)][i]["image"]))
            sheet_rows.append(row)
        ctx.save(f"sheet-{pi + 1}.png", _sheet(sheet_rows))

    # report
    chance = 1 / seeds
    summary["overall"] = []
    lines = [
        "# Linked small renders",
        "",
        f"Model **{model}**, full size {size} px, {steps} steps, CFG {guidance:g}, "
        f"{len(prompts)} prompts × {seeds} seeds (first seed {first_seed}).",
        "",
        "A small render *finds its seed* when its own full render is the most similar of the "
        f"prompt's {seeds} full renders. Chance: {chance:.0%}.",
        "",
        "| Small render | Layout corr. (own) | Layout corr. (other seeds) | Finds its seed: layout | colour | DINO |",
        "|---|---|---|---|---|---|",
    ]
    for (kind, f), agg in sorted(pooled.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        stats = _stats(agg["own"], agg["others"], agg["found"])
        cf = float(np.mean(agg["cf"]))
        df = float(np.mean(agg["df"])) if agg["df"] else None
        summary["overall"].append(
            {"kind": kind, "factor": f, **stats, "colour_found": cf, "dino_found": df}
        )
        lines.append(
            f"| {kind} 1/{f} ({size // f} px) | {stats['own_mean']:.2f} ± {stats['own_sd']:.2f} "
            f"| {stats['others_mean']:.2f} | {stats['found']:.0%} | {cf:.0%} | "
            f"{f'{df:.0%}' if df is not None else '—'} |"
        )
    lines += [
        "",
        "Reading it: linked renders well above chance (and above the plain ones) mean the coarse "
        "noise carries the composition at that scale, so small linked renders can preview seeds. "
        "Near chance means the composition depends on more than the coarse noise there.",
        "",
        "Per-image numbers: results.csv · contact sheets: sheet-N.png (full | linked | plain).",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows_csv[0]))
    writer.writeheader()
    writer.writerows(rows_csv)
    ctx.save("results.csv", buf.getvalue())
    ctx.save("summary.json", json.loads(json.dumps(summary, default=float)))
    ctx.save("report.md", "\n".join(lines) + "\n")
    best = max(summary["overall"], key=lambda r: (r["kind"] == "linked", r["found"]))
    ctx.log(
        f"Done: linked 1/{best['factor']} finds its seed {best['found']:.0%} of the time "
        f"(chance {chance:.0%}). See report.md."
    )
    return summary
