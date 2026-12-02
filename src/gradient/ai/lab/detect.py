# src/gradient/ai/lab/detect.py
"""Region suggestions: an open-vocabulary detector finds faces, eyes, hands, text, or
anything named, as boxes the Explorer can mark, zoom into and fix.

Installed zero-shot detectors (Models tab → Vision), never downloaded on their own:
OWLv2 (google/owlv2-base-patch16-ensemble) or Grounding DINO
(IDEA-Research/grounding-dino-tiny), both through transformers'
AutoModelForZeroShotObjectDetection.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import torch
from PIL import Image

from gradient.core.config import get_setting
from gradient.core.device import get_device

from .features import track_vision_model
from .models import DetectedRegion, DetectRequest, DetectResponse

logger = logging.getLogger(__name__)

#: what each target asks the detector for (several phrases help OWLv2)
TARGETS: dict[str, list[str]] = {
    "faces": ["a human face", "a face"],
    "eyes": ["a human eye", "an eye"],
    "hands": ["a human hand", "a hand"],
    "text": ["text", "lettering", "a sign with words"],
}
#: what Auto fix asks for in the region, per target (before the picture's prompt)
FIX_PROMPTS: dict[str, str] = {
    "faces": "detailed face, natural skin texture, sharp focus",
    "eyes": "detailed eyes, sharp iris, catchlights",
    "hands": "detailed hand, five fingers, natural pose",
    "text": "clear sharp lettering",
}
DETECTOR_TYPES = ("owlv2", "owlvit", "grounding-dino")
_models: dict[str, tuple[str, Any, Any]] = {}


def _model_type(folder) -> str | None:
    try:
        return json.loads((folder / "config.json").read_text(encoding="utf-8")).get("model_type")
    except (OSError, ValueError, AttributeError):
        return None


def installed_detectors() -> list[str]:
    from gradient.model_manager.inventory import find_model_path, list_local_models

    names = []
    for m in list_local_models("vision", with_sizes=False):
        path = find_model_path(m.name, "vision")
        if path and path.is_dir() and _model_type(path) in DETECTOR_TYPES:
            names.append(m.name)
    return names


def load_detector(name: str | None = None) -> tuple[str, str, Any, Any]:
    """(name, model_type, processor, model) of an installed detector."""
    from gradient.model_manager.inventory import find_model_path

    candidates = [name] if name else [get_setting("lab.detector_model"), *installed_detectors()]
    for candidate in dict.fromkeys(c for c in candidates if c):
        if candidate in _models:
            return candidate, *_models[candidate]
        path = find_model_path(candidate, "vision")
        kind = _model_type(path) if path and path.is_dir() else None
        if kind not in DETECTOR_TYPES:
            continue
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        processor = AutoProcessor.from_pretrained(path)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(path, dtype=torch.float32)
        model = model.to(get_device()).eval()
        _models[candidate] = (kind, processor, model)

        def drop(n: str = candidate) -> None:
            from gradient.core.resource_manager import resource_manager

            _models.pop(n, None)
            resource_manager.release(f"vision:{n}")

        track_vision_model(candidate, model, drop)
        return candidate, kind, processor, model
    raise ValueError(
        "No detector installed: download OWLv2 or Grounding DINO in the Models tab → Vision"
    )


def unload_detectors() -> list[str]:
    from gradient.core.resource_manager import resource_manager

    names = list(_models)
    for name in names:
        _models.pop(name, None)
        resource_manager.release(f"vision:{name}")
    return names


def iou(a: list[float], b: list[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def keep_best(
    found: list[DetectedRegion], overlap: float = 0.4, limit: int = 8
) -> list[DetectedRegion]:
    """Greedy non-maximum suppression: the best box of each overlapping group."""
    kept: list[DetectedRegion] = []
    for r in sorted(found, key=lambda r: r.score, reverse=True):
        if all(iou(r.box, k.box) < overlap for k in kept):
            kept.append(r)
        if len(kept) >= limit:
            break
    return kept


def _raw_boxes(kind, processor, model, img: Image.Image, phrases: list[str], threshold: float):
    """[(box, score, phrase)] in image pixels."""
    w, h = img.size
    device = model.device
    with torch.no_grad():
        if kind == "grounding-dino":
            text = ". ".join(p.lower() for p in phrases) + "."
            inputs = processor(images=img, text=text, return_tensors="pt").to(device)
            out = model(**inputs)
            res = processor.post_process_grounded_object_detection(
                out,
                inputs.input_ids,
                threshold=threshold,
                text_threshold=threshold,
                target_sizes=[(h, w)],
            )[0]
            labels = res.get("text_labels", res.get("labels"))
        else:  # OWL-ViT / OWLv2: the image is padded to a square before boxes are made
            length = getattr(model.config.text_config, "max_position_embeddings", 16)
            inputs = processor(
                text=[phrases],
                images=img,
                return_tensors="pt",
                padding="max_length",  # OWL's text tower takes fixed-length queries
                max_length=length,
                truncation=True,
            ).to(device)
            out = model(**inputs)
            side = max(w, h) if kind == "owlv2" else None
            res = processor.post_process_grounded_object_detection(
                outputs=out,
                threshold=threshold,
                target_sizes=[(side, side)] if side else [(h, w)],
                text_labels=[phrases],
            )[0]
            labels = res.get("text_labels")
    boxes = res["boxes"].detach().float().cpu().tolist()
    scores = res["scores"].detach().float().cpu().tolist()
    return list(zip(boxes, scores, labels, strict=False))


def detect(request: DetectRequest) -> DetectResponse:
    from .fixer import _image

    img = _image(request.image_base64)
    w, h = img.size
    name, kind, processor, model = load_detector(request.detector)
    phrase_target: dict[str, str] = {}
    for target in request.targets:
        for phrase in TARGETS.get(target, [target]):
            phrase_target[phrase] = target
    found = []
    for box, score, phrase in _raw_boxes(
        kind, processor, model, img, list(phrase_target), request.threshold
    ):
        x0, y0 = max(0.0, box[0]), max(0.0, box[1])
        x1, y1 = min(float(w), box[2]), min(float(h), box[3])
        if x1 - x0 < request.min_size or y1 - y0 < request.min_size:
            continue
        target = phrase_target.get(str(phrase), str(phrase))
        found.append(
            DetectedRegion(
                label=target, score=round(float(score), 3), box=[x0, y0, x1, y1], phrase=str(phrase)
            )
        )
    regions = keep_best(found, request.overlap, request.max_regions)
    for r in regions:
        r.box = [int(round(v)) for v in r.box]
        r.mask_base64 = box_mask(r.box, w, h, request.grow)
    return DetectResponse(regions=regions, detector=name, width=w, height=h)


def box_mask(box: list[float], width: int, height: int, grow: float = 0.15) -> str:
    """A rectangle mask (PNG data URL) around the box, grown by `grow` × its size."""
    from .fixer import _mask_png

    x0, y0, x1, y1 = box
    gx, gy = (x1 - x0) * grow, (y1 - y0) * grow
    m = np.zeros((height, width), np.float32)
    m[
        max(0, int(y0 - gy)) : min(height, int(np.ceil(y1 + gy))),
        max(0, int(x0 - gx)) : min(width, int(np.ceil(x1 + gx))),
    ] = 1
    return _mask_png(m)
