# src/gradient/ai/pbr/relight.py
"""Relighting with a map set, on the server: the same lighting as the Maps view's lit preview
(frontend/src/lib/pbr.ts), for scripts and the API. Suns and lamps with colour, AO, Blinn-Phong
highlights with the roughness and metallic maps, lamps that repeat across seamless edges.

Arrays are float32 in 0..1, H × W × 3 (normal: OpenGL encoding, green up).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field


class Light(BaseModel):
    kind: Literal["sun", "lamp"] = "sun"
    x: float = Field(default=0.3, description="Over the image, share of its width (0..1)")
    y: float = Field(default=0.3, description="Share of its height (0..1, down)")
    height: float = Field(
        default=0.5, gt=0, le=4, description="A sun's elevation; a lamp's height in half-sides"
    )
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    intensity: float = Field(default=0.75, ge=0, le=10)


class RelightOptions(BaseModel):
    """The defaults are the lit preview's (an albedo with AO)."""

    lights: list[Light] = Field(default_factory=lambda: [Light()])
    ambient: float = Field(default=0.25, ge=0, le=4)
    ambient_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    normal_strength: float = Field(default=1.0, ge=0, le=4)
    ao_strength: float = Field(default=1.0, ge=0, le=1)
    specular: float = Field(default=0.0, ge=0, le=4)
    roughness: float = Field(default=0.6, ge=0, le=1)
    metallic: float = Field(default=0.0, ge=0, le=1)
    exposure: float = Field(default=1.2, ge=0, le=8)
    tile_x: bool = False
    tile_y: bool = False


def _sun(x, y, h):
    return Light(kind="sun", x=x, y=y, height=h, color=(1, 1, 1), intensity=0.75)


#: the Maps view's presets, by name
PRESETS: dict[str, list[Light]] = {
    "One sun (default)": [_sun(0.3, 0.3, 0.5)],
    "Warm key, cool rim": [
        Light(kind="sun", x=0.25, y=0.3, height=0.6, color=(1, 0.85, 0.65), intensity=0.75),
        Light(kind="lamp", x=0.95, y=0.2, height=0.25, color=(0.45, 0.65, 1), intensity=0.9),
    ],
    "Three-point": [
        Light(kind="sun", x=0.25, y=0.25, height=0.7, color=(1, 0.95, 0.9), intensity=0.7),
        Light(kind="sun", x=0.8, y=0.45, height=0.9, color=(0.85, 0.9, 1), intensity=0.3),
        Light(kind="lamp", x=0.5, y=0.02, height=0.2, color=(1, 1, 1), intensity=0.7),
    ],
    "Top light": [Light(kind="sun", x=0.5, y=0.0, height=1.2, color=(1, 1, 1), intensity=0.8)],
    "Red and blue gels": [
        Light(kind="lamp", x=0.05, y=0.4, height=0.35, color=(1, 0.15, 0.2), intensity=1),
        Light(kind="lamp", x=0.95, y=0.4, height=0.35, color=(0.15, 0.35, 1), intensity=1),
    ],
}


def options_for(base: str, preset: str | None = None, **changes) -> RelightOptions:
    """The lit preview's look for an albedo or the picture itself (no AO, gain 1), with a
    preset's lights."""
    picture = base == "picture"
    o = RelightOptions(ao_strength=0.0 if picture else 1.0, exposure=1.0 if picture else 1.2)
    if preset:
        if preset not in PRESETS:
            raise ValueError(f"Unknown light preset {preset!r}: {', '.join(PRESETS)}")
        o.lights = [light.model_copy() for light in PRESETS[preset]]
    return o.model_copy(update=changes)


def light_from_pointer(x: float, y: float, w: int, h: int, elevation: float) -> np.ndarray:
    r = max(w, h) / 2
    v = np.array([(x - w / 2) / r, -(y - h / 2) / r, max(0.05, elevation) * 2], np.float64)
    return v / (np.linalg.norm(v) or 1.0)


def _offset(d: np.ndarray, period: float, tiled: bool) -> np.ndarray:
    return period / (2 * math.pi) * np.sin(2 * math.pi * d / period) if tiled else d


def _distance(d: np.ndarray, period: float, tiled: bool) -> np.ndarray:
    return period / math.pi * np.abs(np.sin(math.pi * d / period)) if tiled else np.abs(d)


def relight(
    color: np.ndarray,
    normal: np.ndarray,
    o: RelightOptions,
    ao: np.ndarray | None = None,
    roughness: np.ndarray | None = None,
    metallic: np.ndarray | None = None,
) -> np.ndarray:
    """Diffuse: colour × (ambient + Σ lights · max(0, N·L)) × AO; specular: Blinn-Phong."""
    h, w = color.shape[:2]
    ns = o.normal_strength
    n = (normal.astype(np.float32) * 2 - 1) * ns
    if ns != 1:
        n[..., 2] = 1 - ns + ns * (normal[..., 2] * 2 - 1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    occ = 1 - o.ao_strength * (1 - ao) if ao is not None else np.ones((h, w), np.float32)
    m = metallic * o.metallic if metallic is not None else np.zeros((h, w), np.float32)
    diffuse = np.broadcast_to(np.array(o.ambient_color, np.float32) * o.ambient, (h, w, 3)).copy()
    spec = np.zeros((h, w, 3), np.float32)
    if o.specular > 0:
        rr = roughness if roughness is not None else np.full((h, w), o.roughness, np.float32)
        shininess = np.clip(2 / np.maximum(0.0025, rr**4) - 2, 1, 512)
        f0 = 0.04 + (color - 0.04) * m[..., None]

    def add(L: np.ndarray, light: Light, att) -> None:
        lambert = (n * L).sum(-1)
        k = np.where(lambert > 0, lambert, 0) * light.intensity * att
        diffuse[...] += k[..., None] * np.array(light.color, np.float32)
        if o.specular > 0:
            half = L + np.array([0, 0, 1], np.float32)
            half /= np.maximum(np.linalg.norm(half, axis=-1, keepdims=True), 1e-6)
            nh = np.maximum(0, (n * half).sum(-1))
            s = o.specular * ((shininess + 8) / 25.13) * nh**shininess * k
            spec[...] += s[..., None] * np.array(light.color, np.float32) * f0

    r = max(w, h) / 2
    qx = ((np.arange(w) + 0.5 - w / 2) / r)[None, :]
    qy = (-(np.arange(h) + 0.5 - h / 2) / r)[:, None]
    for light in o.lights:
        if light.kind == "sun":
            d = light_from_pointer(light.x * w, light.y * h, w, h, light.height)
            add(np.broadcast_to(d.astype(np.float32), (h, w, 3)), light, 1.0)
            continue
        dx = (light.x * w - w / 2) / r - qx
        dy = -(light.y * h - h / 2) / r - qy
        vx = np.broadcast_to(_offset(dx, w / r, o.tile_x), (h, w))
        vy = np.broadcast_to(_offset(dy, h / r, o.tile_y), (h, w))
        vz = np.full((h, w), light.height)
        L = np.stack([vx, vy, vz], -1)
        L = (L / np.maximum(np.linalg.norm(L, axis=-1, keepdims=True), 1e-6)).astype(np.float32)
        cx, cy = _distance(dx, w / r, o.tile_x), _distance(dy, h / r, o.tile_y)
        add(L, light, 1 / (1 + cx**2 + cy**2 + light.height**2))
    kd = ((1 - m) * occ * o.exposure)[..., None]
    out = color * diffuse * kd + spec * (occ * o.exposure)[..., None]
    return np.clip(out, 0, 1)


def _load(path: Path, rgb: bool) -> np.ndarray:
    img = Image.open(path)
    if img.mode in ("I;16", "I"):
        a = np.asarray(img, np.float32) / 65535.0
    else:
        a = np.asarray(img.convert("RGB" if rgb else "L"), np.float32) / 255.0
    return a


def load_set(folder: Path, files: dict[str, str]) -> dict[str, np.ndarray]:
    """The set's maps as arrays (albedo, normal RGB; height, ao, roughness, metallic grey)."""
    out = {}
    for kind in ("albedo", "normal", "height", "ao", "roughness", "metallic"):
        if kind in files and (folder / files[kind]).is_file():
            out[kind] = _load(folder / files[kind], kind in ("albedo", "normal"))
    return out


def set_maps(folder: Path) -> tuple[dict[str, str], dict]:
    """A written set's map files ({kind: file}) and its sidecar."""
    import json

    sidecar = next(folder.glob("*_maps.json"), None)
    stem = sidecar.name.removesuffix("_maps.json") if sidecar else None
    files = {}
    for kind in ("albedo", "normal", "height", "ao", "roughness", "metallic"):
        name = f"{stem}_{kind}.png"
        if stem and (folder / name).is_file():
            files[kind] = name
    try:
        side = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar else {}
    except (OSError, ValueError):
        side = {}
    return files, side


def relight_set(
    folder: Path,
    o: RelightOptions,
    picture: Image.Image | None = None,
) -> Image.Image:
    """Relight a written map set: its albedo, or `picture` (the source image) when given."""
    files, _ = set_maps(folder)
    maps = load_set(folder, files)
    if "normal" not in maps:
        raise ValueError("The set has no normal map")
    h, w = maps["normal"].shape[:2]
    if picture is not None:
        color = np.asarray(picture.convert("RGB").resize((w, h)), np.float32) / 255.0
    else:
        color = maps["albedo"][..., :3]
    out = relight(
        color,
        maps["normal"],
        o,
        ao=maps.get("ao"),
        roughness=maps.get("roughness"),
        metallic=maps.get("metallic"),
    )
    return Image.fromarray((out * 255).round().astype(np.uint8), "RGB")
