# src/gradient/experiments/builtin/linked_noise.py
"""Linked small renders: do small renders preview the full-size render of the same seed?

For each prompt and seed: the full render, then small renders at 1/2, 1/4, 1/8… of its size
whose starting noise is the full render's noise averaged down (linked noise), and, as a
control, ordinary small renders of the same seed. Each small render is compared with every
full render of its prompt: by layout (16×16 brightness correlation), colour layout (4×4 mean
colours), spatial DINO (a vision model's features cell by cell: what is where) and all three
combined. Its own full render's rank among them says whether it previews its seed: first
(top-1), among the first k (top-k), and the mean reciprocal rank; each with chance and a 95%
interval, overall and per prompt, with the render times. Writes report.md, results.csv,
summary.json and a contact sheet per prompt into the experiment.
"""

from __future__ import annotations

import csv
import io
import json
import math
import time

import numpy as np
from PIL import Image, ImageDraw

VERSION = "2"  # 2: spatial DINO, top-k, MRR, intervals, per prompt, times, more prompts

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
            "a fox sitting in a snowy forest clearing",
            "the interior of a cathedral with tall stained glass windows",
            "a vintage car parked in front of a diner",
            "an abstract composition of coloured circles and lines",
        ],
        "help": "Different kinds of picture: more prompts tell more than more seeds",
    },
    "seeds": {
        "type": "int",
        "label": "Seeds per prompt",
        "default": 8,
        "min": 2,
        "max": 200,
        "help": "The candidates a small render picks its seed from (chance: 1 / seeds)",
    },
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
        "type": "choice",
        "label": "Ordinary small renders (control)",
        "options": ["first factor", "every factor", "none"],
        "default": "first factor",
        "help": "The control shows chance level; one factor is usually enough",
    },
    "top_k": {
        "type": "int",
        "label": "Top-k",
        "default": 3,
        "min": 2,
        "max": 20,
        "help": "Also count a seed found when its full render is among the k most similar",
    },
    "dino_grid": {
        "type": "int",
        "label": "Spatial DINO grid",
        "default": 4,
        "min": 0,
        "max": 14,
        "help": "Cells per side compared with a vision model (0: no DINO)",
    },
    "dino_model": {
        "type": "text",
        "label": "Vision model",
        "default": "",
        "help": "A DINO model from the Models tab (empty: the Lab's, DINOv3 or DINOv2)",
        "when": {"dino_grid": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]},
    },
}

GRID = 16  # layout: brightness on a 16×16 grid
COLOUR_GRID = 4
MEASURES = ("layout", "colour", "dino", "combined")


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


def _rank(similarity: np.ndarray, own: int) -> int:
    """1 + how many candidates are more similar than the own one (ties count for it)."""
    return int(1 + (similarity > similarity[own]).sum())


def _z(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval of a rate (Wilson score)."""
    if n == 0:
        return math.nan, math.nan
    p = hits / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(ranks: list[int], k: int) -> dict:
    hits = sum(r <= k for r in ranks)
    lo, hi = wilson(hits, len(ranks))
    return {"rate": hits / len(ranks) if ranks else math.nan, "low": lo, "high": hi}


def _summ(ranks: list[int], k: int | None) -> dict:
    out = {"n": len(ranks), "top1": _rate(ranks, 1), "mrr": float(np.mean([1 / r for r in ranks]))}
    if k:
        out["topk"] = _rate(ranks, k)
    return out


def _pct(r: dict | None, interval: bool = True) -> str:
    if not r or math.isnan(r["rate"]):
        return "—"
    text = f"{r['rate']:.0%}"
    return f"{text} ({r['low']:.0%}–{r['high']:.0%})" if interval else text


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


def _dino(ctx, ids: list[int], grid: int, model: str, first: bool) -> np.ndarray | None:
    """Spatial DINO features (n, cells, dim) of gallery images, or None (said once)."""
    if not grid:
        return None
    try:
        data = ctx.client.embed(output_ids=ids, model=model or None, spatial=grid)
        return np.asarray(data["spatial_embeddings"], np.float32)
    except Exception as e:
        if first:
            ctx.log(f"No DINO comparison ({str(e).splitlines()[0][:120]}); layout and colour only")
        return None


def _header(ctx, model: str) -> list[str]:
    """Where and with what it ran (machine, model identifiers, script version)."""
    info = ctx.run_info() if hasattr(ctx, "run_info") else {}
    lines = []
    machine = info.get("machine") or {}
    if machine:
        gpus = ", ".join(
            f"{g['name']}" + (f" {g['vram_gb']:.0f} GB" if g.get("vram_gb") else "")
            for g in machine.get("gpus") or []
        )
        packages = machine.get("packages") or {}
        lines.append(
            f"Ran {machine.get('time', '')[:16].replace('T', ' ')} on {gpus or machine.get('cpu')}"
            + (f", {machine['ram_gb']:.0f} GB RAM" if machine.get("ram_gb") else "")
            + (f" ({machine['cloud']})" if machine.get("cloud") else "")
            + f"; torch {packages.get('torch', '?')}, diffusers {packages.get('diffusers', '?')}, "
            f"GRADIENT {machine.get('gradient', '?')}; script v{VERSION}."
        )
    for m in info.get("models") or []:
        if m.get("name") == model:
            ident = (
                f"{m['repo_id']}" + (f"@{m['revision'][:10]}" if m.get("revision") else "")
                if m.get("repo_id")
                else f"AutoV2 {m['autov2']}"
                if m.get("autov2")
                else f"fingerprint {m['fingerprint']}"
                if m.get("fingerprint")
                else ""
            )
            if ident:
                lines.append(f"Model identifier: {ident}.")
    return lines


def run(
    ctx,
    model,
    prompts,
    seeds,
    first_seed,
    size,
    factors,
    steps,
    guidance,
    negative_prompt,
    plain="first factor",
    top_k=3,
    dino_grid=4,
    dino_model="",
):
    if isinstance(plain, bool):  # version 1 took yes/no
        plain = "every factor" if plain else "none"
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
    keys = [("linked", f) for f in usable]
    if plain == "every factor":
        keys += [("plain", f) for f in usable]
    elif plain == "first factor":
        keys.append(("plain", usable[0]))
    k = top_k if top_k < seeds else None  # top-k of all the seeds says nothing
    total = len(prompts) * seeds * (1 + len(keys))
    ctx.log(
        f"Linked-noise test v{VERSION}: {len(prompts)} prompts × {seeds} seeds, full {size} px, "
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
    summary: dict = {
        "version": VERSION,
        "model": model,
        "size": size,
        "seeds": seeds,
        "top_k": k,
        "factors": usable,
        "prompts": [],
    }
    pooled: dict[tuple[str, int], dict] = {}
    times: dict[str, list[float]] = {}
    have_dino = False

    def timed(label: str, **params) -> dict:
        t = time.perf_counter()
        r = ctx.render(**base, **params)
        times.setdefault(label, []).append(time.perf_counter() - t)
        return r

    for pi, prompt in enumerate(prompts):
        full: list[dict] = []
        small: dict[tuple[str, int], list[dict]] = {key: [] for key in keys}
        for si in range(seeds):
            seed = first_seed + si
            full.append(timed("full", prompt=prompt, seed=seed, width=size, height=size))
            done += 1
            for kind, f in keys:
                extra = {"linked_noise": f} if kind == "linked" else {}
                small[(kind, f)].append(
                    timed(
                        f"1/{f}",
                        prompt=prompt,
                        seed=seed,
                        width=size // f,
                        height=size // f,
                        **extra,
                    )
                )
                done += 1
            ctx.progress(done, total, f"prompt {pi + 1}, seed {seed}")

        ids = [r["output_id"] for r in full] + [s["output_id"] for key in keys for s in small[key]]
        dino_all = _dino(ctx, ids, dino_grid, dino_model, first=pi == 0)
        dino_full = dino_small = None
        if dino_all is not None:
            have_dino = True
            dino_full = dino_all[:seeds]
            dino_small, at = {}, seeds
            for key in keys:
                dino_small[key] = dino_all[at : at + seeds]
                at += seeds

        full_f = [_features(r["image"]) for r in full]
        prompt_summary = {"prompt": prompt, "results": []}
        for kind, f in keys:
            ranks: dict[str, list[int]] = {m: [] for m in MEASURES}
            own_l, others_l = [], []
            for i, s in enumerate(small[(kind, f)]):
                feat = _features(s["image"])
                sims = {
                    "layout": np.array([_layout(feat, fu) for fu in full_f]),
                    "colour": -np.array([_colour(feat, fu) for fu in full_f]),
                }
                if dino_small is not None:  # mean cosine over the grid's cells
                    sims["dino"] = (dino_full * dino_small[(kind, f)][i][None]).sum(-1).mean(-1)
                sims["combined"] = np.mean([_z(v) for v in sims.values()], axis=0)
                row = {
                    "prompt_index": pi + 1,
                    "prompt": prompt,
                    "seed": full[i]["seed"],
                    "factor": f,
                    "kind": kind,
                    "small_size": size // f,
                    "layout_own": round(float(sims["layout"][i]), 4),
                    "layout_others_mean": round(float(np.mean(np.delete(sims["layout"], i))), 4),
                    "colour_own": round(float(-sims["colour"][i]), 2),
                    "dino_own": round(float(sims["dino"][i]), 4) if "dino" in sims else "",
                }
                for m in MEASURES:
                    r = _rank(sims[m], i) if m in sims else None
                    row[f"{m}_rank"] = r if r is not None else ""
                    if r is not None:
                        ranks[m].append(r)
                row["output_id"] = s["output_id"]
                row["full_output_id"] = full[i]["output_id"]
                rows_csv.append(row)
                own_l.append(float(sims["layout"][i]))
                others_l += np.delete(sims["layout"], i).tolist()
            result = {"kind": kind, "factor": f}
            for m in MEASURES:
                if ranks[m]:
                    result[m] = _summ(ranks[m], k)
            prompt_summary["results"].append(result)
            agg = pooled.setdefault(
                (kind, f), {"own": [], "others": [], **{m: [] for m in MEASURES}}
            )
            agg["own"] += own_l
            agg["others"] += others_l
            for m in MEASURES:
                agg[m] += ranks[m]
        summary["prompts"].append(prompt_summary)

        # contact sheet: up to 8 seeds, full | linked ×f… | plain ×f…
        sheet_rows = []
        for i in range(min(seeds, 8)):
            row = [(f"seed {full[i]['seed']}", full[i]["image"])]
            for kind, f in keys:
                row.append((f"{kind} /{f}", small[(kind, f)][i]["image"]))
            sheet_rows.append(row)
        ctx.save(f"sheet-{pi + 1}.png", _sheet(sheet_rows))

    # ---- report
    chance = 1 / seeds
    chance_k = k / seeds if k else None
    chance_mrr = float(np.mean([1 / r for r in range(1, seeds + 1)]))
    med = {label: float(np.median(v)) for label, v in times.items()}
    summary["chance"] = {"top1": chance, "topk": chance_k, "mrr": chance_mrr}
    summary["seconds_median"] = med
    summary["overall"] = []
    n_found = len(prompts) * seeds
    lines = [
        "# Linked small renders",
        "",
        f"Model **{model}**, full size {size} px, {steps} steps, CFG {guidance:g}, "
        f"{len(prompts)} prompts × {seeds} seeds (first seed {first_seed}).",
        *_header(ctx, model),
        "",
        "A small render *finds its seed* when its own full render is the most similar of the "
        f"prompt's {seeds} full renders (top-1)"
        + (f", or among the {k} most similar (top-{k})" if k else "")
        + f". Chance: {chance:.0%}"
        + (f" (top-{k}: {chance_k:.0%})" if k else "")
        + f"; mean reciprocal rank by chance {chance_mrr:.2f}. "
        f"Each rate has its 95% interval ({n_found} small renders per row).",
        "",
        "Measures: *layout* (brightness on a 16×16 grid), *colour* (4×4 mean colours), "
        + (
            f"*DINO* (a vision model's features on a {dino_grid}×{dino_grid} grid: what is where), "
            if have_dino
            else ""
        )
        + "*combined* (the measures' standardized similarities averaged).",
        "",
    ]
    head = "| Small render | Time | Layout top-1 | Colour top-1 |"
    sep = "|---|---|---|---|"
    if have_dino:
        head += " DINO top-1 |"
        sep += "---|"
    head += " Combined top-1 |" + (f" Combined top-{k} |" if k else "") + " MRR |"
    sep += "---|" + ("---|" if k else "") + "---|"
    lines += [head, sep]
    for (kind, f), agg in sorted(pooled.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        entry = {
            "kind": kind,
            "factor": f,
            "own_mean": float(np.mean(agg["own"])),
            "own_sd": float(np.std(agg["own"])),
            "others_mean": float(np.mean(agg["others"])),
            "found": _rate(agg["layout"], 1)["rate"],  # layout top-1 (as in version 1)
            "seconds_median": med.get(f"1/{f}"),
        }
        for m in MEASURES:
            if agg[m]:
                entry[m] = _summ(agg[m], k)
        summary["overall"].append(entry)
        t = med.get(f"1/{f}")
        cells = [
            f"{kind} 1/{f} ({size // f} px)",
            (f"{t:.1f} s" if t >= 1 else f"{t:.2f} s") if t is not None else "—",
            _pct(entry["layout"]["top1"]),
            _pct(entry["colour"]["top1"]),
        ]
        if have_dino:
            cells.append(_pct(entry.get("dino", {}).get("top1")))
        cells.append(_pct(entry["combined"]["top1"]))
        if k:
            cells.append(_pct(entry["combined"].get("topk")))
        cells.append(f"{entry['combined']['mrr']:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    if "full" in med:
        lines += ["", f"A full render took {med['full']:.1f} s (median)."]

    # per prompt: which pictures preview well (combined top-1 of the linked renders)
    lines += [
        "",
        "Per prompt (linked renders, combined top-1" + (f" / top-{k}" if k else "") + "):",
        "",
    ]
    lines += [
        "| Prompt | " + " | ".join(f"1/{f}" for f in usable) + " |",
        "|---|" + "---|" * len(usable),
    ]
    for ps in summary["prompts"]:
        by_f = {r["factor"]: r for r in ps["results"] if r["kind"] == "linked"}
        cells = []
        for f in usable:
            c = by_f[f]["combined"]
            cells.append(_pct(c["top1"], False) + (f" / {_pct(c['topk'], False)}" if k else ""))
        short = ps["prompt"] if len(ps["prompt"]) <= 48 else ps["prompt"][:47] + "…"
        lines.append(f"| {short} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Reading it: linked renders well above chance (and above the plain ones) mean the coarse "
        "noise carries the composition at that scale, so small linked renders can preview seeds; "
        "top-k says how often the right seed is among the few a preview would keep. Near chance "
        "means the composition depends on more than the coarse noise there. Prompts that "
        "preview badly show where it doesn't hold.",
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
        f"Done: linked 1/{best['factor']} finds its seed {best['combined']['top1']['rate']:.0%} "
        f"of the time, combined (chance {chance:.0%}). See report.md."
    )
    return summary
