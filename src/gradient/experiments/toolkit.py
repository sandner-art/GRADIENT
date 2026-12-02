# src/gradient/experiments/toolkit.py
"""Helpers for experiment scripts (the built-in ones use them; yours can too).

    from gradient.experiments.toolkit import decode, sheet, stable_range, Embedder

Pure functions (numbers, pictures) plus `Embedder`, which asks GRADIENT for DINO and
CLIP/SigLIP embeddings through the API and says plainly when no such model is installed.
"""

from __future__ import annotations

import base64
import io
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


# --------------------------------------------------------------------------- images
def decode(b64: str) -> Image.Image:
    """A base64 image (as the API returns them) as RGB."""
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def pixels(img: Image.Image, size: tuple[int, int] | None = None) -> np.ndarray:
    img = img.convert("RGB")
    if size and img.size != size:
        img = img.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(img, np.float32)


def difference(a: Image.Image, b: Image.Image) -> tuple[float, np.ndarray]:
    """(mean absolute difference in levels 0–255, per-pixel map) at a's size."""
    pa, pb = pixels(a), pixels(b, a.size)
    m = np.abs(pa - pb).mean(-1)
    return float(m.mean()), m


# magma-like ramp, as in the Lab (dark = low, pale yellow = high)
_RAMP = np.array(
    [[0, 0, 4], [59, 15, 112], [140, 41, 129], [222, 73, 104], [254, 159, 109], [252, 253, 191]],
    dtype=np.float32,
)


def heat(values: np.ndarray, scale: float | None = None) -> Image.Image:
    """A 2-D array as a heatmap; `scale` maps to the top colour (default: 99.5th percentile)."""
    top = scale or float(np.percentile(values, 99.5)) or 1e-9
    v = np.clip(values / top, 0, 1) * (len(_RAMP) - 1)
    idx = np.floor(v).astype(int).clip(0, len(_RAMP) - 2)
    frac = (v - idx)[..., None]
    rgb = _RAMP[idx] * (1 - frac) + _RAMP[idx + 1] * frac
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


def sheet(
    rows: Sequence[tuple[str, Sequence[tuple[str, Image.Image | None]]]],
    cell: int = 192,
    label_w: int = 180,
) -> Image.Image:
    """A contact sheet: one row per (row label, [(cell label, image), ...]). Images are scaled
    to the cell (small ones up, nearest-neighbour), None leaves the cell empty."""
    cols = max((len(cells) for _, cells in rows), default=1)
    head = 16
    out = Image.new("RGB", (label_w + cols * cell, max(1, len(rows)) * (cell + head)), (24, 24, 27))
    draw = ImageDraw.Draw(out)
    for r, (label, cells) in enumerate(rows):
        y = r * (cell + head)
        draw.multiline_text((8, y + head + 4), _wrap(label, 26), fill=(235, 235, 235), spacing=3)
        for c, (text, img) in enumerate(cells):
            x = label_w + c * cell
            draw.text((x + 4, y + 2), text[:30], fill=(200, 200, 200))
            if img is None:
                continue
            s = (cell - 6) / max(img.size)
            size = (max(1, round(img.width * s)), max(1, round(img.height * s)))
            method = Image.Resampling.NEAREST if s > 1 else Image.Resampling.LANCZOS
            thumb = img.convert("RGB").resize(size, method)
            out.paste(thumb, (x + (cell - thumb.width) // 2, y + head + (cell - thumb.height) // 2))
    return out


def _wrap(text: str, width: int) -> str:
    words, lines, line = text.split(), [], ""
    for w in words:
        if line and len(line) + 1 + len(w) > width:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    lines.append(line)
    return "\n".join(lines[:8])


# --------------------------------------------------------------------------- numbers
def stable_range(
    values: Sequence[float], rates: Sequence[float], calm: float = 0.5
) -> tuple[float, float] | None:
    """The longest stretch of neighbouring pairs whose change per unit is at most `calm` × the
    biggest one: (first value, last value), or None. rates[i] is between values[i] and [i+1]."""
    if len(values) < 2 or not rates:
        return None
    top = max(rates) or 1e-9
    best: tuple[int, int] | None = None
    start = None
    for i, r in enumerate([*rates, float("inf")]):
        if r <= calm * top:
            start = i if start is None else start
        elif start is not None:
            if best is None or (i - start) > (best[1] - best[0]):
                best = (start, i)
            start = None
    if best is None:
        return None
    return float(values[best[0]]), float(values[best[1]])


def converged_at(values: Sequence[float], drifts: Sequence[float], share: float = 0.2) -> float:
    """The smallest value from which every drift (distance to the last value's result) stays
    at or below `share` × the first value's drift."""
    first = drifts[0] or 1e-9
    for i in range(len(values)):
        if all(d <= share * first for d in drifts[i:]):
            return float(values[i])
    return float(values[-1])


def kick_in(values: Sequence[float], effects: Sequence[float], share: float = 0.25) -> float | None:
    """The smallest value whose effect reaches `share` of the biggest effect."""
    top = max(effects) if effects else 0
    if top <= 0:
        return None
    for v, e in zip(values, effects, strict=False):
        if e >= share * top:
            return float(v)
    return None


def md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    def cell(v: Any) -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.3g}"
        return str(v).replace("|", "\\|")

    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


# --------------------------------------------------------------------------- embeddings
class Embedder:
    """DINO image vectors and CLIP/SigLIP image–text similarity through /lab/embed.
    `dino` / `clip` stay None when no such model is installed (`notes` says why)."""

    def __init__(self, client) -> None:
        self.client = client
        self.notes: list[str] = []
        self.clip_model: str | None = None
        self._dino_ok: bool | None = None
        try:
            names = [m["name"] for m in client.get("/models/local", type="vision")]
        except Exception:
            names = []
        self.clip_model = next(
            (n for n in names if "siglip" in n.lower() or "clip" in n.lower()), None
        )
        if self.clip_model is None:
            self.notes.append("No CLIP/SigLIP model installed: no prompt-adherence numbers")

    def _encode(self, images: Sequence[Image.Image]) -> list[str]:
        out = []
        for img in images:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, "PNG")
            out.append(base64.b64encode(buf.getvalue()).decode())
        return out

    def dino(self, images: Sequence[Image.Image]) -> np.ndarray | None:
        """L2-normalized DINO vectors (rows), or None without a DINO model."""
        if self._dino_ok is False or not images:
            return None
        try:
            vectors = []
            for i in range(0, len(images), 32):
                r = self.client.post("/lab/embed", {"images": self._encode(images[i : i + 32])})
                vectors += r["image_embeddings"]
            self._dino_ok = True
            return np.asarray(vectors, np.float32)
        except Exception as e:
            self._dino_ok = False
            self.notes.append(f"No DINO comparison ({str(e).splitlines()[0][:120]})")
            return None

    def adherence(self, images: Sequence[Image.Image], texts: Sequence[str]) -> list[float] | None:
        """CLIP/SigLIP similarity of each image with its text, or None without such a model."""
        if self.clip_model is None or not images:
            return None
        try:
            sims: list[float] = []
            for i in range(0, len(images), 32):
                r = self.client.post(
                    "/lab/embed",
                    {
                        "images": self._encode(images[i : i + 32]),
                        "texts": list(texts[i : i + 32]),
                        "feature_model": self.clip_model,
                    },
                )
                ims = np.asarray(r["image_embeddings"], np.float32)
                txs = np.asarray(r["text_embeddings"], np.float32)
                sims += [float(a @ b) for a, b in zip(ims, txs, strict=True)]
            return sims
        except Exception as e:
            self.notes.append(f"No adherence numbers ({str(e).splitlines()[0][:120]})")
            self.clip_model = None
            return None
