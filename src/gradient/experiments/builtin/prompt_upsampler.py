# src/gradient/experiments/builtin/prompt_upsampler.py
"""Prompt upsampler: does a short request rewritten in detail make better images, and at what cost?

For each short request and seed it renders the request as written and each upsampler's
version of it, with the same seed: FLUX.3's prompt upsampler and, to compare, any other model
given the same system prompt (Ollama, an OpenAI-compatible server, or a local one). Measured
against the short request, i.e. what was asked: **adherence** (CLIP/SigLIP similarity of the
image to the request), **variety** across seeds (spatial DINO: do detailed prompts fix the
composition?), whether quoted text is kept verbatim, and the upsampler's time and length.
Differences are paired (same request and seed) with 95% intervals. Writes report.md,
results.csv, prompts.json, prompts.md, summary.json and a sheet per request.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re

import numpy as np
from PIL import Image, ImageDraw

VERSION = "1"

PARAMETERS = {
    "model": {
        "type": "model",
        "label": "Image model",
        "required": True,
        "help": "FLUX.3 [klein] is what the upsampler writes for; others work as a comparison",
    },
    "requests": {
        "type": "lines",
        "label": "Short requests (one per line)",
        "default": [
            "a cat on a windowsill",
            'a bakery storefront with a sign that says "FRESH BREAD"',
            "three red apples to the left of a blue bowl",
            "a portrait of an old sailor",
            "a dragon made of glass",
            "a cozy reading nook",
            "a futuristic city at dusk",
            "a child flying a kite on a beach",
        ],
        "help": "What a person would type; one with quoted text checks that text is kept",
    },
    "upsamplers": {
        "type": "lines",
        "label": "Upsamplers",
        "default": ["local"],
        "help": "One per line: local (the installed FLUX.3 upsampler), local:<vision model>, "
        "ollama:<model> or openai:<model>; all get the FLUX.3 upsampler's system prompt",
    },
    "seeds": {"type": "int", "label": "Seeds per request", "default": 4, "min": 2, "max": 64},
    "first_seed": {"type": "int", "label": "First seed", "default": 1000, "min": 0},
    "size": {"type": "int", "label": "Size (px, square)", "default": 1024, "min": 64, "max": 2048},
    "steps": {
        "type": "int",
        "label": "Steps",
        "default": 16,
        "min": 1,
        "max": 150,
        "help": "FLUX.3 [klein]: 16; its base model: 50",
    },
    "guidance": {
        "type": "float",
        "label": "CFG",
        "default": 1.0,
        "min": 0,
        "max": 30,
        "help": "FLUX.3 [klein]: 1 (distilled); its base model: 3.5",
    },
    "clip_model": {
        "type": "text",
        "label": "CLIP / SigLIP model (adherence)",
        "default": "",
        "help": "A CLIP or SigLIP model from the Models tab (empty: the first one installed)",
    },
    "dino_model": {
        "type": "text",
        "label": "DINO model (variety)",
        "default": "",
        "help": "Empty: the first DINO installed, else the Lab's",
    },
    "dino_grid": {"type": "int", "label": "Spatial DINO grid", "default": 4, "min": 1, "max": 14},
}

QUOTED = re.compile(r"\"([^\"]+)\"|“([^”]+)”|'([^']{2,})'")
BOOT = 2000


def _quoted(text: str) -> list[str]:
    return [next(g for g in m.groups() if g) for m in QUOTED.finditer(text)]


def _boot(values: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """Mean and its 95% bootstrap interval."""
    values = np.asarray(values, float)
    if len(values) == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(BOOT, len(values))).mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = hits / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _arm_spec(line: str) -> dict:
    backend, _, model = line.strip().partition(":")
    backend = backend.strip().lower()
    if backend not in ("local", "ollama", "openai"):
        raise ValueError(
            f"Upsampler '{line}': local, local:<model>, ollama:<model> or openai:<model>"
        )
    return {"label": line.strip(), "backend": backend, "model": model.strip() or None}


def _pick(ctx, families: tuple[str, ...], given: str) -> str | None:
    if given:
        return given
    try:
        models = ctx.client.get("/models/local", type="vision")
    except Exception:
        return None
    for family in families:
        for m in models:
            if (m.get("family") or "").startswith(family):
                return m["name"]
    return None


def _embed(ctx, ids: list[int], **kw) -> dict:
    """Embeddings in chunks (the endpoint takes up to 256 images)."""
    out: dict = {"image_embeddings": [], "spatial_embeddings": []}
    for at in range(0, len(ids), 64):
        part = ctx.client.embed(output_ids=ids[at : at + 64], **kw)
        out["image_embeddings"] += part["image_embeddings"]
        out["spatial_embeddings"] += part.get("spatial_embeddings") or []
    return out


def _sheet(rows: list[list[tuple[str, Image.Image]]], cell: int = 192) -> Image.Image:
    cols = max(len(r) for r in rows)
    label_h = 16
    sheet = Image.new("RGB", (cols * cell, len(rows) * (cell + label_h)), (24, 24, 27))
    draw = ImageDraw.Draw(sheet)
    for r, row in enumerate(rows):
        y = r * (cell + label_h)
        for c, (label, img) in enumerate(row):
            thumb = img.copy()
            thumb.thumbnail((cell - 4, cell - 4), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (c * cell + (cell - thumb.width) // 2, y + label_h))
            draw.text((c * cell + 4, y + 2), label[:28], fill=(230, 230, 230))
    return sheet


def _header(ctx) -> list[str]:
    info = ctx.run_info() if hasattr(ctx, "run_info") else {}
    m = info.get("machine") or {}
    if not m:
        return []
    gpus = ", ".join(
        g["name"] + (f" {g['vram_gb']:.0f} GB" if g.get("vram_gb") else "")
        for g in m.get("gpus") or []
    )
    p = m.get("packages") or {}
    return [
        f"Ran {m.get('time', '')[:16].replace('T', ' ')} on {gpus or m.get('cpu')}"
        + (f" ({m['cloud']})" if m.get("cloud") else "")
        + f"; torch {p.get('torch', '?')}, diffusers {p.get('diffusers', '?')}, "
        f"transformers {p.get('transformers', '?')}, GRADIENT {m.get('gradient', '?')}; "
        f"script v{VERSION}."
    ]


def run(
    ctx,
    model,
    requests,
    upsamplers,
    seeds,
    first_seed,
    size,
    steps,
    guidance,
    clip_model="",
    dino_model="",
    dino_grid=4,
):
    requests = [r.strip() for r in requests if r.strip()]
    arms = [_arm_spec(u) for u in upsamplers if u.strip()]
    if not requests or not arms:
        raise ValueError("Give at least one request and one upsampler")
    clip = _pick(ctx, ("siglip", "clip"), clip_model)
    dino = _pick(ctx, ("dinov",), dino_model)
    if not clip:
        ctx.log("No CLIP or SigLIP model installed: adherence is skipped (Models tab → Vision)")
    labels = ["as written"] + [a["label"] for a in arms]
    total = len(requests) * seeds * len(labels)
    ctx.log(
        f"Prompt upsampler test v{VERSION}: {len(requests)} requests × {seeds} seeds × "
        f"{len(labels)} prompts ({', '.join(labels)}), {total} renders",
        model=model,
    )

    # 1 · upsample every request with every upsampler, then free them before rendering
    prompts: dict[str, dict[str, dict]] = {r: {"as written": {"prompt": r}} for r in requests}
    for arm in arms:
        for r in requests:
            body = {"prompt": r, "backend": arm["backend"]}
            if arm["model"]:
                body["model"] = arm["model"]
            try:
                out = ctx.client.post("/prompts/upsample", body)
                quoted = _quoted(r)
                prompts[r][arm["label"]] = {
                    "prompt": out["prompt"],
                    "model": out["model"],
                    "seconds": out["seconds"],
                    "words": len(out["prompt"].split()),
                    "quoted": quoted,
                    "quoted_kept": all(q in out["prompt"] for q in quoted) if quoted else None,
                }
            except Exception as e:
                raise RuntimeError(f"Upsampler {arm['label']} failed on '{r}': {e}") from e
        ctx.log(f"Upsampled {len(requests)} requests with {arm['label']}")
    ctx.save("prompts.json", prompts)
    md = ["# Prompts", ""]
    for r, versions in prompts.items():
        md += [f"## {r}", ""]
        for label, v in versions.items():
            if label != "as written":
                md += [
                    f"**{label}** ({v['words']} words, {v['seconds']:.1f} s)",
                    "",
                    v["prompt"],
                    "",
                ]
    ctx.save("prompts.md", "\n".join(md) + "\n")
    try:
        ctx.client.post("/system/unload", {"targets": ["vision", "llm"]})
    except Exception:
        pass

    # 2 · render: same seeds for every version of a request
    outputs: dict[tuple[int, str, int], dict] = {}
    done = 0
    for ri, r in enumerate(requests):
        for si in range(seeds):
            seed = first_seed + si
            for label in labels:
                outputs[(ri, label, si)] = ctx.render(
                    model_id=model,
                    prompt=prompts[r][label]["prompt"],
                    seed=seed,
                    width=size,
                    height=size,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                )
                done += 1
            ctx.progress(done, total, f"request {ri + 1}, seed {seed}")
        rows = [
            [
                (f"{label} · {first_seed + si}", outputs[(ri, label, si)]["image"])
                for label in labels
            ]
            for si in range(min(seeds, 6))
        ]
        ctx.save(f"sheet-{ri + 1}.png", _sheet(rows))

    keys = list(outputs)
    ids = [outputs[k]["output_id"] for k in keys]
    # 3 · adherence: the image against the short request (what was asked)
    adherence: dict = {}
    if clip:
        try:
            images = np.asarray(_embed(ctx, ids, model=clip)["image_embeddings"], np.float32)
            texts = np.asarray(
                ctx.client.post("/lab/embed", {"texts": requests, "feature_model": clip})[
                    "text_embeddings"
                ],
                np.float32,
            )
            for k, v in zip(keys, images, strict=True):
                adherence[k] = float(v @ texts[k[0]])
        except Exception as e:
            ctx.log(f"No adherence ({str(e).splitlines()[0][:120]})")
    # 4 · variety: spatial DINO distance between the seeds of one request and version
    variety: dict = {}
    try:
        cells = np.asarray(
            _embed(ctx, ids, model=dino or None, spatial=dino_grid)["spatial_embeddings"],
            np.float32,
        )
        by_key = dict(zip(keys, cells, strict=True))
        for ri in range(len(requests)):
            for label in labels:
                group = [by_key[(ri, label, si)] for si in range(seeds)]
                d = [
                    1 - float((group[a] * group[b]).sum(-1).mean())
                    for a in range(seeds)
                    for b in range(a + 1, seeds)
                ]
                variety[(ri, label)] = float(np.mean(d))
    except Exception as e:
        ctx.log(f"No variety measure ({str(e).splitlines()[0][:120]})")

    # 5 · results
    rows_csv = []
    for (ri, label, si), out in outputs.items():
        v = prompts[requests[ri]][label]
        rows_csv.append(
            {
                "request_index": ri + 1,
                "request": requests[ri],
                "version": label,
                "seed": first_seed + si,
                "adherence": round(adherence[(ri, label, si)], 4) if adherence else "",
                "variety_of_request_version": round(variety[(ri, label)], 4) if variety else "",
                "prompt_words": len(v["prompt"].split()),
                "upsampler_seconds": v.get("seconds", ""),
                "quoted_kept": v.get("quoted_kept", ""),
                "output_id": out["output_id"],
            }
        )
    summary: dict = {"version": VERSION, "model": model, "requests": len(requests), "seeds": seeds,
                     "clip_model": clip, "dino_model": dino, "arms": []}  # fmt: skip
    for label in labels:
        entry: dict = {"version": label}
        if adherence:
            vals = [
                adherence[(ri, label, si)] for ri in range(len(requests)) for si in range(seeds)
            ]
            entry["adherence"] = _boot(vals)
        if variety:
            entry["variety"] = _boot([variety[(ri, label)] for ri in range(len(requests))])
        if label != "as written":
            if adherence:
                diff = [
                    adherence[(ri, label, si)] - adherence[(ri, "as written", si)]
                    for ri in range(len(requests))
                    for si in range(seeds)
                ]
                wins = sum(d > 0 for d in diff)
                entry["adherence_gain"] = _boot(diff, seed=1)
                entry["better_share"] = (wins / len(diff), *_wilson(wins, len(diff)))
            if variety:
                entry["variety_change"] = _boot(
                    [
                        variety[(ri, label)] - variety[(ri, "as written")]
                        for ri in range(len(requests))
                    ],
                    seed=2,
                )
            vs = [prompts[r][label] for r in requests]
            entry["seconds"] = float(np.mean([v["seconds"] for v in vs]))
            entry["words"] = float(np.mean([v["words"] for v in vs]))
            kept = [v["quoted_kept"] for v in vs if v["quoted_kept"] is not None]
            entry["quoted_kept"] = (sum(kept), len(kept)) if kept else None
        summary["arms"].append(entry)

    def ci(t, fmt="{:.3f}"):
        return f"{fmt.format(t[0])} ({fmt.format(t[1])} – {fmt.format(t[2])})" if t else "—"

    lines = [
        "# Prompt upsampler",
        "",
        f"Image model **{model}**, {size} px, {steps} steps, CFG {guidance:g}; {len(requests)} "
        f"requests × {seeds} seeds (first seed {first_seed}), the same seeds for every version.",
        *_header(ctx),
        "",
        f"*Adherence*: {clip or '—'} similarity of the image to the **short request** (what was "
        "asked; CLIP reads at most 77 tokens, so the request, not the long prompt). *Variety*: "
        f"spatial DINO distance between the seeds of a request ({dino or 'the Lab DINO'}, "
        f"{dino_grid}×{dino_grid}); lower means the prompt fixes the composition. Means with "
        "95% bootstrap intervals; gains are paired (same request and seed).",
        "",
        "| Version | Adherence | Gain vs as written | Better than as written | Variety | Variety change "
        "| Words | Upsampler s | Quoted text kept |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for e in summary["arms"]:
        better = e.get("better_share")
        kept = e.get("quoted_kept")
        lines.append(
            "| "
            + " | ".join(
                [
                    e["version"],
                    ci(e.get("adherence")),
                    ci(e.get("adherence_gain"), "{:+.3f}") if "adherence_gain" in e else "—",
                    f"{better[0]:.0%} ({better[1]:.0%}–{better[2]:.0%})" if better else "—",
                    ci(e.get("variety")),
                    ci(e.get("variety_change"), "{:+.3f}") if "variety_change" in e else "—",
                    f"{e['words']:.0f}"
                    if "words" in e
                    else f"{np.mean([len(r.split()) for r in requests]):.0f}",
                    f"{e['seconds']:.1f}" if "seconds" in e else "—",
                    f"{kept[0]}/{kept[1]}" if kept else "—",
                ]
            )
            + " |"
        )
    if adherence:
        lines += ["", "Per request (adherence, mean over seeds):", ""]
        lines += ["| Request | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        for ri, r in enumerate(requests):
            cells = [
                f"{np.mean([adherence[(ri, label, si)] for si in range(seeds)]):.3f}"
                for label in labels
            ]
            short = r if len(r) <= 48 else r[:47] + "…"
            lines.append(f"| {short} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Reading it: a gain whose interval stays above 0 means the upsampled prompts match the "
        "request better; a variety change below 0 means they also fix the composition more "
        "(fewer surprises between seeds). CLIP similarity is a coarse judge: check the sheets.",
        "",
        "Prompts: prompts.md (all versions) · per image: results.csv · sheets: sheet-N.png "
        "(rows: seeds; columns: the versions).",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows_csv[0]))
    writer.writeheader()
    writer.writerows(rows_csv)
    ctx.save("results.csv", buf.getvalue())
    ctx.save("summary.json", json.loads(json.dumps(summary, default=float)))
    ctx.save("report.md", "\n".join(lines) + "\n")
    ctx.log("Done. See report.md.")
    return summary
