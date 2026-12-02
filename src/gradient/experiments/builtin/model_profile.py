# src/gradient/experiments/builtin/model_profile.py
"""Model profile: CFG range, steps, rhythm, variety and adherence on control prompts

For each control prompt (faces, hands, text, straight lines, gradients, texture, counting, a
neutral object): a CFG sweep (where the image is stable, where it jumps), a steps sweep (when
more steps stop changing it), formation (how early it settles), seed variance (how much is
left to chance), the guidance map (where and when the prompt pushes) and, with a CLIP/SigLIP
model installed, prompt adherence. Writes a profile card (report.md), profile.json,
results.csv and a sheet of maps per prompt, so models (or quantizations, samplers, versions)
compare on the same footing.
"""

from __future__ import annotations

import csv
import io

import numpy as np

from gradient.client import GradientError
from gradient.experiments.toolkit import (
    Embedder,
    converged_at,
    decode,
    md_table,
    sheet,
    stable_range,
)

PROBES = [
    "close portrait of a woman, soft side light, natural skin",
    "two hands holding a white coffee cup, close-up",
    'a shop sign above a door that says "OPEN 24H"',
    "a modern interior with tall windows, wide angle, straight lines",
    "a clear sky over a calm sea at dusk, smooth gradient",
    "knitted wool texture, macro photograph",
    "three red apples to the left of a blue bowl on a table",
    "a white ceramic vase on a grey table, studio light",
]

PARAMETERS = {
    "model": {"type": "model", "label": "Model", "required": True},
    "prompts": {"type": "lines", "label": "Control prompts (one per line)", "default": PROBES},
    "size": {
        "type": "int",
        "label": "Size (px, square)",
        "default": 1024,
        "min": 64,
        "max": 2048,
        "help": "The model's own size: 512 for SD 1.5, 1024 for SDXL and FLUX",
    },
    "steps": {"type": "int", "label": "Steps (base)", "default": 28, "min": 1, "max": 150},
    "guidance": {"type": "float", "label": "CFG (base)", "default": 5.0, "min": 0, "max": 30},
    "seed": {"type": "int", "label": "Seed", "default": 1234, "min": 0},
    "negative_prompt": {"type": "text", "label": "Negative prompt", "default": ""},
    "quantization": {
        "type": "text",
        "label": "Quantization",
        "default": "",
        "help": "e.g. bnb-4bit or gguf:<file>; empty: the model's default",
    },
    "cfg_values": {
        "type": "floats",
        "label": "CFG sweep",
        "default": [1.5, 2.5, 3.5, 5, 7, 9, 12],
        "help": "Empty or one value: no CFG sweep",
    },
    "step_values": {
        "type": "ints",
        "label": "Steps sweep",
        "default": [8, 12, 16, 24, 32, 48],
        "min": 1,
        "max": 200,
        "help": "Empty or one value: no steps sweep",
    },
    "variety_seeds": {
        "type": "int",
        "label": "Seeds for variety",
        "default": 6,
        "min": 0,
        "max": 16,
        "help": "0: no seed variance",
    },
    "formation": {"type": "bool", "label": "Formation (settle time)", "default": True},
    "guidance_map": {"type": "bool", "label": "Guidance map", "default": True},
}


def _render_count(n_prompts, cfg_values, step_values, variety_seeds, formation, guidance_map):
    per = (len(cfg_values) if len(cfg_values) > 1 else 0) + (
        len(step_values) if len(step_values) > 1 else 0
    )
    per += variety_seeds + int(formation) + int(guidance_map)
    return n_prompts * max(per, 1)


def run(
    ctx,
    model,
    prompts,
    size,
    steps,
    guidance,
    seed,
    negative_prompt,
    quantization,
    cfg_values,
    step_values,
    variety_seeds,
    formation,
    guidance_map,
):
    base = {
        "model_id": model,
        "width": size,
        "height": size,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "seed": seed,
        "negative_prompt": negative_prompt or None,
        "quantization": quantization or None,
    }
    cfg_values = sorted(set(cfg_values))
    step_values = sorted(set(step_values))
    total = _render_count(
        len(prompts), cfg_values, step_values, variety_seeds, formation, guidance_map
    )
    ctx.log(f"Model profile of {model}: {len(prompts)} prompts, about {total} renders", model=model)
    emb = Embedder(ctx.client)
    notes: list[str] = []
    probes: list[dict] = []
    sheet_rows = []
    done = 0

    for i, prompt in enumerate(prompts):
        req = {**base, "prompt": prompt}
        probe: dict = {"prompt": prompt}
        cells: list = []
        render = None

        if len(cfg_values) > 1:
            sweep = ctx.client.lab(
                "sensitivity",
                {"base_request": req, "parameter": "guidance_scale", "values": cfg_values},
            )
            done += len(cfg_values)
            values = [r["value"] for r in sweep["renders"]]
            basis = [
                p["feature_rate"] if p["feature_rate"] is not None else p["rate"]
                for p in sweep["pairs"]
            ]
            stable = stable_range(values, basis)
            jumps = [f"{p['low']:g}→{p['high']:g}" for p in sweep["pairs"] if p["jump"]]
            images = [decode(r["image_base64"]) for r in sweep["renders"]]
            adherence = emb.adherence(images, [prompt] * len(images))
            best = None
            if adherence:
                top = max(adherence)
                good = [v for v, a in zip(values, adherence, strict=True) if a >= 0.97 * top]
                best = (min(good), max(good))
            probe["cfg"] = {
                "values": values,
                "change_per_unit": basis,
                "stable": stable,
                "jumps": jumps,
                "adherence": adherence,
                "adherence_best": best,
            }
            peak = max(range(len(sweep["pairs"])), key=lambda k: basis[k])
            cells.append(
                (
                    f"CFG {sweep['pairs'][peak]['low']:g}→{sweep['pairs'][peak]['high']:g}",
                    decode(sweep["pairs"][peak]["map_base64"]),
                )
            )
            ref = next(r for r in sweep["renders"] if r["value"] == sweep["reference_value"])
            render = decode(ref["image_base64"])
            ctx.progress(done, total, f"prompt {i + 1}: CFG sweep")

        if len(step_values) > 1:
            sweep = ctx.client.lab(
                "sensitivity",
                {
                    "base_request": {**req, "num_inference_steps": max(step_values)},
                    "parameter": "num_inference_steps",
                    "values": step_values,
                },
            )
            done += len(step_values)
            values = [r["value"] for r in sweep["renders"]]
            drifts = [r["drift"] for r in sweep["renders"]]
            probe["steps"] = {
                "values": values,
                "drift_from_most": drifts,
                "enough": converged_at(values, drifts),
            }
            ctx.progress(done, total, f"prompt {i + 1}: steps sweep")

        if formation:
            start = ctx.client.lab("explore/start", {"base_request": req, "frames": 6})
            done += 1
            if start.get("settle_median") is not None:
                probe["settle_share"] = start["settle_median"] / start["steps"]
                cells.append(("settles (dark early)", decode(start["settle_overlay_base64"])))
            render = render or decode(start["image_base64"])
            ctx.progress(done, total, f"prompt {i + 1}: formation")

        if variety_seeds:
            var = ctx.client.lab(
                "variance-map",
                {"base_request": req, "at": [0], "branches": variety_seeds},
            )
            done += variety_seeds
            point = var["points"][0]
            probe["variety"] = {
                "spread": point["spread"],
                "feature_spread": point["feature_spread"],
            }
            cells.append(("left to chance", decode(point["overlay_base64"])))
            render = render or decode(var["image_base64"])
            ctx.progress(done, total, f"prompt {i + 1}: seed variance")

        if guidance_map:
            try:
                g = ctx.client.lab("guidance-map", {"base_request": req})
                half = max(1, len(g["push"]) // 2)
                probe["guidance_early"] = float(sum(g["push"][:half]))
                cells.append(("prompt pushes", decode(g["overlay_base64"])))
                render = render or decode(g["image_base64"])
            except GradientError as e:
                if i == 0:
                    notes.append(f"No guidance map: {e.detail[:160]}")
                guidance_map = False
            done += 1
            ctx.progress(done, total, f"prompt {i + 1}: guidance")

        if render is not None and "cfg" not in probe:
            a = emb.adherence([render], [prompt])
            probe["adherence"] = a[0] if a else None
        elif "cfg" in probe and probe["cfg"]["adherence"]:
            ref_i = probe["cfg"]["values"].index(
                min(probe["cfg"]["values"], key=lambda v: abs(v - guidance))
            )
            probe["adherence"] = probe["cfg"]["adherence"][ref_i]
        probes.append(probe)
        sheet_rows.append((prompt, [("render", render), *cells]))

    # ---------------------------------------------------------------- the card
    def median(xs):
        xs = [x for x in xs if x is not None]
        return float(np.median(xs)) if xs else None

    card: dict = {"model": model, "size": size, "steps": steps, "cfg": guidance, "seed": seed}
    if quantization:
        card["quantization"] = quantization
    stables = [p["cfg"]["stable"] for p in probes if p.get("cfg") and p["cfg"]["stable"]]
    if stables:
        card["cfg_stable"] = [median([s[0] for s in stables]), median([s[1] for s in stables])]
    bests = [
        p["cfg"]["adherence_best"] for p in probes if p.get("cfg") and p["cfg"]["adherence_best"]
    ]
    if bests:
        card["cfg_adherence"] = [median([b[0] for b in bests]), median([b[1] for b in bests])]
    jumps = {}
    for p in probes:
        for j in (p.get("cfg") or {}).get("jumps", []):
            jumps.setdefault(j, []).append(p["prompt"][:40])
    card["cfg_jumps"] = jumps
    enough = [p["steps"]["enough"] for p in probes if p.get("steps")]
    if enough:
        card["steps_enough"] = {"median": median(enough), "max": max(enough)}
    card["settle_share"] = median([p.get("settle_share") for p in probes])
    card["variety_spread"] = median([(p.get("variety") or {}).get("spread") for p in probes])
    card["adherence"] = median([p.get("adherence") for p in probes])
    card["guidance_early"] = median([p.get("guidance_early") for p in probes])

    def rng(r):
        return f"{r[0]:g}–{r[1]:g}" if r else "—"

    lines = [f"# Model profile: {model}", ""]
    lines.append(
        f"{len(prompts)} control prompts at {size} px, base {steps} steps, CFG {guidance:g}, "
        f"seed {seed}{', ' + quantization if quantization else ''}."
    )
    lines += ["", "## Card", ""]
    rows = [
        ("CFG: stable (image changes little)", rng(card.get("cfg_stable"))),
        ("CFG: best prompt adherence (CLIP/SigLIP)", rng(card.get("cfg_adherence"))),
        (
            "CFG: jumps (composition flips)",
            "; ".join(f"{k} ({len(v)} prompts)" for k, v in jumps.items()) or "none",
        ),
        (
            "Steps: enough (later steps change ≤ 20 %)",
            f"{card['steps_enough']['median']:g} (median), {card['steps_enough']['max']:g} (worst prompt)"
            if enough
            else "—",
        ),
        (
            "Settles: half the image by",
            f"{card['settle_share']:.0%} of the run" if card["settle_share"] is not None else "—",
        ),
        (
            "Variety: seed spread (levels per pixel)",
            f"{card['variety_spread']:.1f}" if card["variety_spread"] is not None else "—",
        ),
        (
            "Adherence (CLIP/SigLIP, base settings)",
            f"{card['adherence']:.3f}" if card["adherence"] is not None else "—",
        ),
        (
            "Guidance: push in the first half",
            f"{card['guidance_early']:.0%}" if card["guidance_early"] is not None else "—",
        ),
    ]
    lines.append(md_table(["", ""], rows))
    lines += ["", "## Per prompt", ""]
    per_rows = []
    for p in probes:
        c = p.get("cfg") or {}
        per_rows.append(
            (
                p["prompt"][:60],
                rng(c.get("stable")),
                ", ".join(c.get("jumps") or []) or "—",
                (p.get("steps") or {}).get("enough"),
                f"{p['settle_share']:.0%}" if p.get("settle_share") is not None else None,
                (p.get("variety") or {}).get("spread"),
                p.get("adherence"),
            )
        )
    lines.append(
        md_table(
            [
                "Prompt",
                "CFG stable",
                "CFG jumps",
                "Steps enough",
                "Settles by",
                "Seed spread",
                "Adherence",
            ],
            per_rows,
        )
    )
    lines += [
        "",
        "Reading it: *stable* means the image changes little between neighbouring CFG values "
        "(not that it is good: check adherence and the sheets). *Jumps* are where the "
        "composition flips. *Seed spread* is how much new seeds change the image: low = the "
        "prompt fixes it, high = more variety (or a loose prompt). The sheets (sheet-N.png) show "
        "the render, the biggest CFG change, when each place settles, what is left to chance and "
        "where the prompt pushes.",
    ]
    if notes or emb.notes:
        lines += ["", "Notes: " + "; ".join(dict.fromkeys(notes + emb.notes))]

    # results.csv: one row per prompt and swept value
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["prompt", "measure", "value", "change_per_unit_to_next", "drift", "adherence"])
    for p in probes:
        c = p.get("cfg")
        if c:
            for k, v in enumerate(c["values"]):
                w.writerow(
                    [
                        p["prompt"],
                        "cfg",
                        v,
                        c["change_per_unit"][k] if k < len(c["change_per_unit"]) else "",
                        "",
                        c["adherence"][k] if c["adherence"] else "",
                    ]
                )
        s = p.get("steps")
        if s:
            for v, d in zip(s["values"], s["drift_from_most"], strict=True):
                w.writerow([p["prompt"], "steps", v, "", d, ""])

    for start in range(0, len(sheet_rows), 4):
        ctx.save(f"sheet-{start // 4 + 1}.png", sheet(sheet_rows[start : start + 4]))
    ctx.save("results.csv", buf.getvalue())
    ctx.save("profile.json", {"card": card, "prompts": probes, "notes": notes + emb.notes})
    ctx.save("report.md", "\n".join(lines) + "\n")
    ctx.log(
        f"Profile done: CFG stable {rng(card.get('cfg_stable'))}, "
        f"steps enough {card['steps_enough']['median']:g}"
        if enough
        else "Profile done"
    )
    return card
