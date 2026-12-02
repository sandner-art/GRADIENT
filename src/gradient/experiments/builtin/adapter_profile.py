# src/gradient/experiments/builtin/adapter_profile.py
"""LoRA, embedding or style profile: working range, where it acts, leakage, variety

Finds how to use a LoRA, a textual-inversion embedding or a prompt style with a model. On
subject prompts (where it should act) it renders without it and at each strength, same
seed: where it kicks in, where it jumps or loses the prompt (the working range), and where in
the image it acts (effect map). On neutral prompts it measures leakage (does it change images
it shouldn't?). Also: dependence on the trigger word (LoRAs), loss of variety across seeds,
and for styles the Style check over positions and start points (the best placement).
Strength: the LoRA's weight; the embedding's weight in the prompt, as (name:w); for a style,
where in the run it starts (0 = from the first step = strongest; SD 1.x/2.x and SDXL).
"""

from __future__ import annotations

import csv
import io
import re

import numpy as np

from gradient.client import GradientError
from gradient.experiments.toolkit import (
    Embedder,
    difference,
    heat,
    kick_in,
    md_table,
    sheet,
)

PARAMETERS = {
    "model": {"type": "model", "label": "Model", "required": True},
    "kind": {
        "type": "choice",
        "label": "What to profile",
        "options": ["lora", "embedding", "style"],
        "default": "lora",
    },
    "lora": {"when": {"kind": "lora"}, "type": "lora", "label": "LoRA", "default": ""},
    "trigger": {
        "when": {"kind": "lora"},
        "type": "text",
        "label": "LoRA trigger word(s)",
        "default": "",
        "help": "Added to the subject prompts when the LoRA is on; also tested without it",
    },
    "embedding": {
        "when": {"kind": "embedding"},
        "type": "embedding",
        "label": "Embedding",
        "default": "",
    },
    "placement": {
        "when": {"kind": "embedding"},
        "type": "choice",
        "label": "Embedding goes into",
        "options": ["prompt", "negative"],
        "default": "prompt",
    },
    "style": {"when": {"kind": "style"}, "type": "style", "label": "Style", "default": ""},
    "position": {
        "when": {"kind": "style"},
        "type": "choice",
        "label": "Style position",
        "options": ["template", "before", "after", "chunk", "blocks"],
        "default": "template",
    },
    "compare_positions": {
        "when": {"kind": "style"},
        "type": "bool",
        "label": "Style: compare positions and starts (Style check)",
        "default": True,
    },
    "prompts": {
        "type": "lines",
        "label": "Subject prompts (where it should act)",
        "default": [
            "portrait of a person, soft light",
            "a small house in a meadow",
            "a cup of coffee on a wooden table",
        ],
    },
    "neutral": {
        "type": "lines",
        "label": "Neutral prompts (it shouldn't change these)",
        "default": ["a white ceramic vase on a grey table", "a modern interior, wide angle"],
    },
    "values": {
        "type": "floats",
        "label": "Strengths",
        "default": [],
        "help": "Empty: LoRA 0.25–1.5, embedding 0.5–1.5, style start 0–0.7",
    },
    "reference": {
        "type": "float",
        "label": "Usual strength",
        "default": None,
        "help": "Empty: 1 for LoRAs and embeddings, 0 for styles",
    },
    "variety_seeds": {
        "type": "int",
        "label": "Seeds for variety",
        "default": 4,
        "min": 0,
        "max": 12,
    },
    "size": {"type": "int", "label": "Size (px, square)", "default": 1024, "min": 64, "max": 2048},
    "steps": {"type": "int", "label": "Steps", "default": 28, "min": 1, "max": 150},
    "guidance": {"type": "float", "label": "CFG", "default": 5.0, "min": 0, "max": 30},
    "seed": {"type": "int", "label": "Seed", "default": 1234, "min": 0},
}

DEFAULTS = {
    "lora": ([0.25, 0.5, 0.75, 1.0, 1.25, 1.5], 1.0),
    "embedding": ([0.5, 0.75, 1.0, 1.25, 1.5], 1.0),
    "style": ([0.0, 0.1, 0.2, 0.3, 0.5, 0.7], 0.0),
}
UNIT = {"lora": "weight", "embedding": "weight", "style": "start"}


def run(
    ctx,
    model,
    kind,
    lora,
    trigger,
    embedding,
    placement,
    style,
    position,
    compare_positions,
    prompts,
    neutral,
    values,
    reference,
    variety_seeds,
    size,
    steps,
    guidance,
    seed,
):
    name = {"lora": lora, "embedding": embedding, "style": style}[kind]
    if not name:
        raise ValueError(f"Pick the {kind} to profile")
    default_values, default_ref = DEFAULTS[kind]
    values = sorted(set(values or default_values))
    ref = default_ref if reference is None else float(reference)
    if kind == "style" and any(not 0 <= v < 1 for v in [*values, ref]):
        raise ValueError("Style starts are shares of the run: 0 to below 1")
    if ref not in values:
        values = sorted({*values, ref})
    notes: list[str] = []
    if kind == "embedding" and placement == "negative":
        values = [1.0]
        ref = 1.0
        notes.append("A negative embedding is profiled on/off only (no weights in the negative)")
    if kind == "style":
        notes.append("Style start works on SD 1.x/2.x and SDXL; other models apply the whole style")
    base = {
        "model_id": model,
        "width": size,
        "height": size,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "seed": seed,
    }

    def off(prompt: str) -> dict:
        return {**base, "prompt": prompt}

    def on(prompt: str, strength: float, with_trigger: bool = True) -> dict:
        r = {**base, "prompt": prompt}
        if kind == "lora":
            r["loras"] = [{"name": lora, "weight": strength}]
            if trigger and with_trigger:
                r["prompt"] = f"{prompt}, {trigger}"
        elif kind == "embedding":
            word = re.sub(r"\.(safetensors|pt|bin)$", "", embedding, flags=re.IGNORECASE)
            token = word if strength == 1 else f"({word}:{strength:g})"
            if placement == "negative":
                r["negative_prompt"] = word
            else:
                r["prompt"] = f"{prompt}, {token}"
                r["prompt_syntax"] = "a1111"
        else:
            r.update(styles=[style], style_position=position, style_start=strength)
        return r

    n_sub, n_neu = len(prompts), len(neutral)
    total = n_sub * (1 + len(values) + (1 if kind == "lora" and trigger else 0)) + 2 * n_neu
    total += 2 * variety_seeds
    ctx.log(f"Profile of {kind} {name} on {model}: about {total} renders", model=model)
    emb = Embedder(ctx.client)
    done = 0
    subjects, rows_sheet, csv_rows = [], [], []

    for i, prompt in enumerate(prompts):
        base_img = ctx.render(**off(prompt))["image"]
        renders = []
        for v in values:
            renders.append(ctx.render(**on(prompt, v))["image"])
            done += 1
        done += 1
        effects = [difference(base_img, im)[0] for im in renders]
        dino = emb.dino([base_img, *renders])
        dists = [float(1 - dino[0] @ d) for d in dino[1:]] if dino is not None else None
        adher = emb.adherence([base_img, *renders], [prompt] * (len(renders) + 1))
        strength_curve = dists or effects
        rates = [
            abs(strength_curve[k + 1] - strength_curve[k]) / abs(values[k + 1] - values[k])
            for k in range(len(values) - 1)
        ]
        median = float(np.median(rates)) if rates else 0.0
        jumps = [
            (values[k], values[k + 1]) for k, r in enumerate(rates) if median and r >= 2 * median
        ]
        # style start: smaller = stronger, so it "kicks in" from the top of the list down
        order = list(range(len(values)))[::-1] if kind == "style" else list(range(len(values)))
        kick = kick_in([values[k] for k in order], [strength_curve[k] for k in order])
        breaks = []
        if adher:
            keep = [a / adher[0] for a in adher[1:]]
            breaks = [v for v, k in zip(values, keep, strict=True) if k < 0.9]
        ref_k = values.index(ref)
        effect_map = difference(base_img, renders[ref_k])[1]
        trig = None
        if kind == "lora" and trigger:
            no_trig = ctx.render(**on(prompt, ref, with_trigger=False))["image"]
            done += 1
            trig = difference(base_img, no_trig)[0] / (effects[ref_k] or 1e-9)
        subjects.append(
            {
                "prompt": prompt,
                "values": values,
                "effect": effects,
                "dino": dists,
                "adherence_kept": [a / adher[0] for a in adher[1:]] if adher else None,
                "kick_in": kick,
                "jumps": jumps,
                "loses_prompt_at": breaks,
                "effect_at_reference": effects[ref_k],
                "trigger_share": trig,
            }
        )
        for k, v in enumerate(values):
            csv_rows.append(
                [
                    "subject",
                    prompt,
                    v,
                    round(effects[k], 3),
                    "" if dists is None else round(dists[k], 4),
                    "" if not adher else round(adher[k + 1] / adher[0], 4),
                ]
            )
        scale = float(np.percentile(effect_map, 99.5)) or 1e-9
        rows_sheet.append(
            (
                prompt,
                [
                    ("without", base_img),
                    (f"{UNIT[kind]} {ref:g}", renders[ref_k]),
                    ("where it acts", heat(effect_map, scale)),
                    *[(f"{UNIT[kind]} {v:g}", im) for v, im in zip(values, renders, strict=True)],
                ],
            )
        )
        ctx.progress(done, total, f"subject prompt {i + 1}")

    leak = []
    for j, prompt in enumerate(neutral):
        a = ctx.render(**off(prompt))["image"]
        b = ctx.render(**on(prompt, ref, with_trigger=False))["image"]
        done += 2
        e, m = difference(a, b)
        leak.append({"prompt": prompt, "effect": e})
        csv_rows.append(["neutral", prompt, ref, round(e, 3), "", ""])
        rows_sheet.append(
            (
                f"(neutral) {prompt}",
                [("without", a), (f"{UNIT[kind]} {ref:g}", b), ("where it acts", heat(m))],
            )
        )
        ctx.progress(done, total, f"neutral prompt {j + 1}")

    variety = None
    if variety_seeds and prompts:
        spreads = []
        for req in (off(prompts[0]), on(prompts[0], ref)):
            v = ctx.client.lab(
                "variance-map", {"base_request": req, "at": [0], "branches": variety_seeds}
            )
            spreads.append(v["points"][0]["spread"])
            done += variety_seeds
        variety = {
            "without": spreads[0],
            "with": spreads[1],
            "ratio": spreads[1] / (spreads[0] or 1e-9),
        }
        ctx.progress(done, total, "variety")

    style_rows = None
    if kind == "style" and compare_positions and prompts:
        try:
            check = ctx.client.lab(
                "style-check",
                {
                    "base_request": off(prompts[0]),
                    "styles": [style],
                    "positions": ["template", "before", "after", "chunk"],
                    "style_starts": [0.0, 0.2, 0.4],
                    "num_seeds": 2,
                },
            )
            style_rows = [
                {
                    "position": r["position"],
                    "start": r["start"],
                    "strength": r.get("strength_rel"),
                    "content": r.get("content_rel"),
                    "consistency": r.get("consistency"),
                }
                for r in check["rows"]
            ]
        except GradientError as e:
            if "vision feature model" in e.detail:
                notes.append(
                    "Style placements need a vision model: install DINOv2 small (Models tab)"
                )
            else:
                notes.append(f"Style check: {e.detail[:160]}")

    # ---------------------------------------------------------------- the card
    def med(xs):
        xs = [x for x in xs if x is not None]
        return float(np.median(xs)) if xs else None

    kicks = [s["kick_in"] for s in subjects]
    lost = [min(s["loses_prompt_at"]) if s["loses_prompt_at"] else None for s in subjects]
    jumps_all = sorted({j for s in subjects for j in s["jumps"]})
    sub_effect = med([s["effect_at_reference"] for s in subjects])
    leak_effect = med([x["effect"] for x in leak])
    leakage = (leak_effect / sub_effect) if (sub_effect and leak_effect is not None) else None
    card = {
        "kind": kind,
        "name": name,
        "model": model,
        "reference": ref,
        "kicks_in": med(kicks),
        "loses_prompt_from": med(lost),
        "jumps": jumps_all,
        "effect_at_reference": sub_effect,
        "leakage": leakage,
        "trigger_share": med([s["trigger_share"] for s in subjects]),
        "variety": variety,
        "content_kept_at_reference": med(
            [s["adherence_kept"][s["values"].index(ref)] for s in subjects if s["adherence_kept"]]
        ),
        "style_placements": style_rows,
    }
    if kind == "style":
        lo, hi = card["loses_prompt_from"], card["kicks_in"]
        working = (
            f"start {lo if lo is not None else min(values):g} to {hi:g}" if hi is not None else "—"
        )
    else:
        hi = card["loses_prompt_from"]
        working = (
            f"{card['kicks_in']:g} to {hi if hi is not None else max(values):g}"
            if card["kicks_in"] is not None
            else "—"
        )
    card["working_range"] = working
    if style_rows:
        ok = [r for r in style_rows if r["content"] is None or r["content"] >= 0.95]
        pick = max(ok or style_rows, key=lambda r: r["strength"] or 0)
        card["best_placement"] = pick

    def pct(x):
        return f"{x:.0%}" if x is not None else "—"

    target = (
        "—"
        if leakage is None
        else "targeted (acts on the subject)"
        if leakage < 0.35
        else "broad (acts on everything: a style)"
        if leakage > 0.75
        else "partly targeted"
    )
    lines = [f"# {kind.capitalize()} profile: {name}", ""]
    lines.append(
        f"On **{model}**, {size} px, {steps} steps, CFG {guidance:g}, seed {seed}; usual strength "
        f"{ref:g}; {len(prompts)} subject and {len(neutral)} neutral prompts."
    )
    lines += ["", "## Card", ""]
    rows = [
        ("Working range", working),
        ("Kicks in at", f"{card['kicks_in']:g}" if card["kicks_in"] is not None else "—"),
        (
            "Loses the prompt from (content < 90 %)",
            f"{card['loses_prompt_from']:g}"
            if card["loses_prompt_from"] is not None
            else "not in this range",
        ),
        ("Jumps (composition flips)", ", ".join(f"{a:g}→{b:g}" for a, b in jumps_all) or "none"),
        ("Where it acts", target),
        ("Leakage on neutral prompts (vs subject)", pct(leakage)),
        (
            "Content kept at the usual strength (CLIP/SigLIP)",
            pct(card["content_kept_at_reference"]),
        ),
        (
            "Effect without the trigger word",
            pct(card["trigger_share"]) if kind == "lora" and trigger else "—",
        ),
        (
            "Variety across seeds (with / without)",
            pct(variety["ratio"]) if variety else "—",
        ),
    ]
    if card.get("best_placement"):
        b = card["best_placement"]
        rows.append(
            (
                "Best style placement",
                f"{b['position']}, start {b['start']:g} (strength {b['strength'] or 0:.2f}, "
                f"content {pct(b['content'])})",
            )
        )
    lines.append(md_table(["", ""], rows))
    lines += ["", "## Per prompt", ""]
    lines.append(
        md_table(
            ["Prompt", "Kicks in", "Jumps", "Loses prompt at", f"Effect at {ref:g} (levels)"],
            [
                (
                    s["prompt"][:60],
                    s["kick_in"],
                    ", ".join(f"{a:g}→{b:g}" for a, b in s["jumps"]) or "—",
                    ", ".join(f"{v:g}" for v in s["loses_prompt_at"]) or "—",
                    s["effect_at_reference"],
                )
                for s in subjects
            ]
            + [(f"(neutral) {x['prompt'][:50]}", None, None, None, x["effect"]) for x in leak],
        )
    )
    if style_rows:
        lines += ["", "## Style placements (Style check, first subject prompt)", ""]
        lines.append(
            md_table(
                [
                    "Position",
                    "Start",
                    "Strength (1 = like a new seed)",
                    "Content kept",
                    "Consistency",
                ],
                [
                    (r["position"], r["start"], r["strength"], r["content"], r["consistency"])
                    for r in style_rows
                ],
            )
        )
    lines += [
        "",
        "Reading it: the *working range* runs from where it visibly kicks in to where it starts "
        "to lose the prompt (or the top of the tested range). *Where it acts* compares its "
        "effect on neutral prompts with the subject prompts: a character or object LoRA should "
        "be targeted, a style is broad by design. A big drop in *variety* means it pulls every "
        "seed towards the same picture. The sheets show the image without it, at the usual "
        "strength, where it acts, and every strength.",
    ]
    if notes or emb.notes:
        lines += ["", "Notes: " + "; ".join(dict.fromkeys(notes + emb.notes))]

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["set", "prompt", "strength", "effect_levels", "dino_distance", "content_kept"])
    w.writerows(csv_rows)
    for start in range(0, len(rows_sheet), 4):
        ctx.save(f"sheet-{start // 4 + 1}.png", sheet(rows_sheet[start : start + 4], cell=160))
    ctx.save("results.csv", buf.getvalue())
    ctx.save(
        "profile.json",
        {"card": card, "subjects": subjects, "neutral": leak, "notes": notes + emb.notes},
    )
    ctx.save("report.md", "\n".join(lines) + "\n")
    ctx.log(f"{kind.capitalize()} profile done: working range {working}; {target}")
    return card
