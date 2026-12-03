# src/gradient/api/endpoints/lab.py
"""Research tools: Taylor preview, attention maps, token ablation, layer listing.

Structural modulation lanes are part of every generation request (`modulation` field),
so they work from /generate/* as well as from the Lab UI.
"""

import asyncio
import logging

from fastapi import APIRouter, Body, HTTPException, Query
from PIL import Image

from gradient.ai.diffusion.loading import get_loaded_entry
from gradient.ai.lab.ablation import token_ablation
from gradient.ai.lab.attention import attention_maps
from gradient.ai.lab.concept_attention import concept_attention_maps, concept_support
from gradient.ai.lab.detect import detect
from gradient.ai.lab.embed import decode_image, embed
from gradient.ai.lab.explorer import explore_branches, explore_map, explore_start, explore_tokens
from gradient.ai.lab.fixer import auto_fix, canvas, orbit, paste, roll, upscale, zoom
from gradient.ai.lab.maps import guidance_map, sensitivity_sweep, variance_map
from gradient.ai.lab.models import (
    AblationRequest,
    AblationResponse,
    AttentionMapRequest,
    AttentionMapResponse,
    ConceptAttentionRequest,
    ConceptAttentionResponse,
    DetectRequest,
    DetectResponse,
    EmbedRequest,
    EmbedResponse,
    ExploreBranchesRequest,
    ExploreBranchesResponse,
    ExploreMapRequest,
    ExploreMapResponse,
    ExploreStartRequest,
    ExploreStartResponse,
    ExploreTokensRequest,
    ExploreTokensResponse,
    FixAutoRequest,
    FixAutoResponse,
    FixCanvasRequest,
    FixCanvasResponse,
    FixOrbitRequest,
    FixOrbitResponse,
    FixPasteRequest,
    FixPasteResponse,
    FixRollRequest,
    FixRollResponse,
    FixUpscaleRequest,
    FixUpscaleResponse,
    FixZoomRequest,
    FixZoomResponse,
    GuidanceMapRequest,
    GuidanceMapResponse,
    QuantReportRequest,
    QuantReportResponse,
    RedrawModel,
    RedrawRequest,
    RefocusRequest,
    RefocusResponse,
    SensitivityRequest,
    SensitivityResponse,
    StyleCheckRequest,
    StyleCheckResponse,
    TaylorRequest,
    TaylorResponse,
    VarianceRequest,
    VarianceResponse,
)
from gradient.ai.lab.probes import attention_layers
from gradient.ai.lab.quant_report import quantization_report
from gradient.ai.lab.redraw import redraw
from gradient.ai.lab.refocus import refocus
from gradient.ai.lab.style_check import style_check
from gradient.ai.lab.taylor import taylor_preview
from gradient.api.job_kinds import label_for, register_lab_kind
from gradient.core.jobs import PRIORITY_INTERACTIVE, job_queue
from gradient.core.scheduling import run_gpu_task

from .generate import to_http_error

logger = logging.getLogger(__name__)
router = APIRouter()

# Lab tools run as interactive queue jobs (ahead of batch renders) and are saved as runs
TAYLOR = register_lab_kind("taylor", taylor_preview, TaylorRequest)
ATTENTION = register_lab_kind("attention", attention_maps, AttentionMapRequest)
CONCEPTS = register_lab_kind("concept_attention", concept_attention_maps, ConceptAttentionRequest)
ABLATION = register_lab_kind("token_ablation", token_ablation, AblationRequest)
QUANTIZATION = register_lab_kind("quantization", quantization_report, QuantReportRequest)
STYLE_CHECK = register_lab_kind("style_check", style_check, StyleCheckRequest)
EXPLORE_START = register_lab_kind("explore_start", explore_start, ExploreStartRequest, save=False)
EXPLORE_MAP = register_lab_kind("explore_map", explore_map, ExploreMapRequest)
EXPLORE_TOKENS = register_lab_kind(
    "explore_tokens", explore_tokens, ExploreTokensRequest, save=False
)
EXPLORE_BRANCHES = register_lab_kind("explore_branches", explore_branches, ExploreBranchesRequest)
FIX_PASTE = register_lab_kind("fix_paste", paste, FixPasteRequest)
FIX_UPSCALE = register_lab_kind("fix_upscale", upscale, FixUpscaleRequest)
REFOCUS = register_lab_kind("refocus", refocus, RefocusRequest)
FIX_AUTO = register_lab_kind("fix_auto", auto_fix, FixAutoRequest)
REDRAW = register_lab_kind("redraw", redraw, RedrawRequest)
SENSITIVITY = register_lab_kind("sensitivity", sensitivity_sweep, SensitivityRequest)
VARIANCE = register_lab_kind("variance_map", variance_map, VarianceRequest)
GUIDANCE_MAP = register_lab_kind("guidance_map", guidance_map, GuidanceMapRequest)


@router.post(
    "/lab/embed",
    response_model=EmbedResponse,
    summary="Image and text embeddings (DINO, CLIP, SigLIP) for other apps' metrics",
)
async def lab_embed(request: EmbedRequest = Body(...)):
    """L2-normalized embeddings, e.g. for ArtAgents' LoRA test scores (fidelity to the
    training images, drift, and prompt adherence with a CLIP model). Runs between renders
    (it shares the GPU lock) and is not saved."""
    from gradient.gallery.store import output_path

    if not (request.images or request.output_ids or request.texts):
        raise HTTPException(status_code=422, detail="Send images, output_ids or texts.")
    try:
        images = [await asyncio.to_thread(decode_image, b) for b in request.images]
        for output_id in request.output_ids:
            path = await output_path(output_id)
            images.append(await asyncio.to_thread(lambda p=path: Image.open(p).convert("RGB")))
    except (KeyError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e).strip("'\"")) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    try:
        return await run_gpu_task(
            embed, images, request.texts, request.feature_model, request.spatial
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


async def _run_lab(kind: str, request, priority: int = PRIORITY_INTERACTIVE):
    payload = request.model_dump(mode="json")
    return await job_queue.run(kind, payload, label_for(kind, payload), priority)


@router.post(
    "/lab/quantization-report",
    response_model=QuantReportResponse,
    summary="Render with full precision and quantized variants; compare images and analyses",
)
async def handle_quantization_report(request: QuantReportRequest = Body(...)):
    try:
        # long: waits its turn like a render instead of jumping the queue
        return await _run_lab(QUANTIZATION, request, priority=0)
    except Exception as e:
        raise to_http_error(e, "quantization report") from e


@router.post(
    "/lab/style-check",
    response_model=StyleCheckResponse,
    summary="Render styles × positions × seeds; score style strength and content kept",
)
async def handle_style_check(request: StyleCheckRequest = Body(...)):
    try:
        return await _run_lab(STYLE_CHECK, request, priority=0)  # long, like a render
    except Exception as e:
        raise to_http_error(e, "style check") from e


@router.post(
    "/lab/explore/start",
    response_model=ExploreStartResponse,
    summary="Explorer: render (or replay a path) and show how the image formed",
)
async def handle_explore_start(request: ExploreStartRequest = Body(...)):
    try:
        return await _run_lab(EXPLORE_START, request)
    except Exception as e:
        raise to_http_error(e, "explorer") from e


@router.post(
    "/lab/explore/map",
    response_model=ExploreMapResponse,
    summary="Explorer: when does a region settle? (branches at several steps, measured)",
)
async def handle_explore_map(request: ExploreMapRequest = Body(...)):
    try:
        return await _run_lab(EXPLORE_MAP, request)
    except Exception as e:
        raise to_http_error(e, "explorer map") from e


@router.post(
    "/lab/explore/tokens",
    response_model=ExploreTokensResponse,
    summary="Explorer: which words act on a region, with alternatives",
)
async def handle_explore_tokens(request: ExploreTokensRequest = Body(...)):
    try:
        return await _run_lab(EXPLORE_TOKENS, request)
    except Exception as e:
        raise to_http_error(e, "explorer words") from e


@router.post(
    "/lab/explore/branches",
    response_model=ExploreBranchesResponse,
    summary="Explorer: render branches of a region (seeds, words, mixes, LoRA weights)",
)
async def handle_explore_branches(request: ExploreBranchesRequest = Body(...)):
    try:
        return await _run_lab(EXPLORE_BRANCHES, request)
    except Exception as e:
        raise to_http_error(e, "explorer branches") from e


@router.post(
    "/lab/fix/zoom",
    response_model=FixZoomResponse,
    summary="Zoom in: the region with context, upscaled to the model's size (explore it next)",
)
async def handle_fix_zoom(request: FixZoomRequest = Body(...)):
    try:
        return await asyncio.to_thread(zoom, request)  # image work only, no model
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post(
    "/lab/fix/canvas",
    response_model=FixCanvasResponse,
    summary="Pan or zoom out: the new view, the kept part in place, and the region to generate",
)
async def handle_fix_canvas(request: FixCanvasRequest = Body(...)):
    try:
        return await asyncio.to_thread(canvas, request)  # image work only, no model
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post(
    "/lab/fix/paste",
    response_model=FixPasteResponse,
    summary="Zoom in: paste a fixed crop back (colour matched, feathered inside the region)",
)
async def handle_fix_paste(request: FixPasteRequest = Body(...)):
    try:
        return await _run_lab(FIX_PASTE, request)
    except Exception as e:
        raise to_http_error(e, "paste back") from e


@router.post(
    "/lab/fix/upscale",
    response_model=FixUpscaleResponse,
    summary="Upscale by tiles: enlarge, then redraw each tile's detail at the model's size",
)
async def handle_fix_upscale(request: FixUpscaleRequest = Body(...)):
    try:
        return await _run_lab(FIX_UPSCALE, request, priority=0)  # long, like a render
    except Exception as e:
        raise to_http_error(e, "tiled upscale") from e


@router.post(
    "/lab/fix/detect",
    response_model=DetectResponse,
    summary="Find faces, eyes, hands, text (or any phrase): regions to mark and fix",
)
async def handle_fix_detect(request: DetectRequest = Body(...)):
    try:
        return await run_gpu_task(detect, request)  # a model on the GPU, nothing saved
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.get(
    "/lab/detectors",
    response_model=list[str],
    summary="Installed detectors (OWLv2, Grounding DINO)",
)
async def handle_detectors():
    from gradient.ai.lab.detect import installed_detectors

    return await asyncio.to_thread(installed_detectors)


@router.post(
    "/lab/fix/auto",
    response_model=FixAutoResponse,
    summary="Auto fix: each region (marked or found) zoomed, candidates branched, the best pasted",
)
async def handle_fix_auto(request: FixAutoRequest = Body(...)):
    try:
        return await _run_lab(FIX_AUTO, request, priority=0)  # long, like a render
    except Exception as e:
        raise to_http_error(e, "auto fix") from e


@router.post(
    "/lab/fix/roll",
    response_model=FixRollResponse,
    summary="Shift a seamless texture by half: its seams in the middle, marked to redraw",
)
async def handle_fix_roll(request: FixRollRequest = Body(...)):
    try:
        return await asyncio.to_thread(roll, request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post(
    "/lab/fix/orbit",
    response_model=FixOrbitResponse,
    summary="Turn the view slightly by depth; the hidden parts are marked to draw",
)
async def handle_fix_orbit(request: FixOrbitRequest = Body(...)):
    try:
        return await run_gpu_task(orbit, request)  # a depth model may run
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post(
    "/lab/fix/redraw",
    response_model=ExploreBranchesResponse,
    summary="Redraw the region with another model (inpainting, an edit model); as branches",
)
async def handle_fix_redraw(request: RedrawRequest = Body(...)):
    try:
        return await _run_lab(REDRAW, request, priority=0)
    except Exception as e:
        raise to_http_error(e, "redraw") from e


@router.get(
    "/lab/redraw-models",
    response_model=list[RedrawModel],
    summary="Installed diffusion models and how each can redraw a region",
)
async def handle_redraw_models():
    from gradient.ai.lab.redraw import describe_model
    from gradient.model_manager.inventory import list_model_names

    def models():
        names = sorted(
            set(list_model_names("diffusers"))
            | {n for n in list_model_names("checkpoints") if not n.lower().endswith(".gguf")}
        )
        return [describe_model(n) for n in names]

    return await asyncio.to_thread(models)


@router.get(
    "/lab/depth-models",
    response_model=list[str],
    summary="Installed depth models for Refocus (Depth Anything V2 and 3)",
)
async def handle_depth_models():
    from gradient.ai.lab.depth import installed_depth_models

    return await asyncio.to_thread(installed_depth_models)


@router.post(
    "/lab/fix/refocus",
    response_model=RefocusResponse,
    summary="Refocus: a depth-layered lens blur around a new focal plane, and where to redraw",
)
async def handle_fix_refocus(request: RefocusRequest = Body(...)):
    try:
        return await _run_lab(REFOCUS, request)
    except Exception as e:
        raise to_http_error(e, "refocus") from e


@router.post(
    "/lab/taylor-preview",
    response_model=TaylorResponse,
    summary="Image + d(image)/d(guidance) for instant previews",
)
async def handle_taylor(request: TaylorRequest = Body(...)):
    try:
        return await _run_lab(TAYLOR, request)
    except Exception as e:
        raise to_http_error(e, "Taylor preview") from e


@router.post(
    "/lab/attention-maps",
    response_model=AttentionMapResponse,
    summary="Per-word cross-attention maps (SD 1.x/SDXL)",
)
async def handle_attention_maps(request: AttentionMapRequest = Body(...)):
    try:
        return await _run_lab(ATTENTION, request)
    except Exception as e:
        raise to_http_error(e, "attention maps") from e


@router.post(
    "/lab/concept-attention",
    response_model=ConceptAttentionResponse,
    summary="ConceptAttention saliency maps and segmentation (FLUX.1, FLUX.2, SD3/3.5)",
)
async def handle_concept_attention(request: ConceptAttentionRequest = Body(...)):
    try:
        return await _run_lab(CONCEPTS, request)
    except Exception as e:
        raise to_http_error(e, "concept attention") from e


@router.post(
    "/lab/token-ablation",
    response_model=AblationResponse,
    summary="Leave-one-word-out influence, measured with DINO features",
)
async def handle_token_ablation(request: AblationRequest = Body(...)):
    try:
        return await _run_lab(ABLATION, request)
    except Exception as e:
        raise to_http_error(e, "token ablation") from e


@router.get(
    "/lab/layers",
    summary="Attention layer names of a model (for modulation targets and attention maps)",
)
async def handle_layers(model_id: str = Query(...)):
    try:
        entry = await run_gpu_task(get_loaded_entry, model_id)
        layers = attention_layers(entry.pipeline)
    except Exception as e:
        raise to_http_error(e, "layer listing") from e
    prefixes = sorted({name.split(".")[0] for name in (layer["name"] for layer in layers)})
    suggestions = [f"{p}.*" for p in prefixes]
    if any(layer["kind"] == "cross" for layer in layers):
        suggestions = ["*attn2", *[f"{p}.*attn2" for p in prefixes], *suggestions]
    support = concept_support(entry.pipeline)
    return {
        "model_id": model_id,
        "pipeline": entry.pipeline_class,
        "layers": layers,
        "suggestions": suggestions,
        # ConceptAttention: number of double-stream blocks (0 = use cross-attention maps instead)
        "concept_blocks": support[1] if support else 0,
    }


# --------------------------------------------------------------------------- analysis maps
@router.post(
    "/lab/sensitivity",
    response_model=SensitivityResponse,
    summary="Sweep CFG, steps, a LoRA's or a word's weight: change per unit, maps, jumps",
)
async def handle_sensitivity(request: SensitivityRequest = Body(...)):
    try:
        return await _run_lab(SENSITIVITY, request, priority=0)  # several renders
    except Exception as e:
        raise to_http_error(e, "sensitivity sweep") from e


@router.post(
    "/lab/variance-map",
    response_model=VarianceResponse,
    summary="Seed variance (from step 0) or uncertainty (from a later step): per-pixel spread",
)
async def handle_variance_map(request: VarianceRequest = Body(...)):
    try:
        return await _run_lab(VARIANCE, request, priority=0)
    except Exception as e:
        raise to_http_error(e, "variance map") from e


@router.post(
    "/lab/guidance-map",
    response_model=GuidanceMapResponse,
    summary="Where and when the prompt pushes: conditional − unconditional per step",
)
async def handle_guidance_map(request: GuidanceMapRequest = Body(...)):
    try:
        return await _run_lab(GUIDANCE_MAP, request)
    except Exception as e:
        raise to_http_error(e, "guidance map") from e
