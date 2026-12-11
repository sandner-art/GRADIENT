# src/gradient/ai/lab/models.py
"""Request/response models for the Lab endpoints (/api/v1/lab/*)."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from gradient.ai.diffusion.models import Text2ImageRequest


class TaylorRequest(BaseModel):
    base_request: Text2ImageRequest
    method: Literal["auto", "jvp", "finite_difference"] = Field(
        default="auto",
        description="jvp: exact forward-mode derivative (SD 1.x/SDXL); finite_difference: any model (3 renders)",
    )
    delta: float | None = Field(
        default=None, gt=0, description="Finite-difference step (default 0.5)"
    )


class TaylorResponse(BaseModel):
    method: str
    guidance_scale: float
    seed: int
    base_image_base64: str
    tangent_png_base64: str = Field(
        ..., description="RGB tangent encoded as 8-bit: value = 128 + 127 * tangent / tangent_scale"
    )
    tangent_scale: float
    magnitude_heatmap_base64: str
    mean_abs_tangent: float
    performance_ms: float
    note: str | None = Field(
        default=None, description="E.g. why 'auto' fell back from JVP to finite differences"
    )


class AttentionMapRequest(BaseModel):
    base_request: Text2ImageRequest
    words: list[str] | None = Field(
        default=None, description="Words to map (default: every word in the prompt)"
    )
    layers: str = Field(
        default="*attn2", description="Glob over attention layer names (comma-separated allowed)"
    )
    start: float = Field(default=0.0, ge=0, le=1, description="First step to record (fraction)")
    end: float = Field(
        default=1.0, ge=0, le=1, description="Stop recording at this fraction of the steps"
    )


class WordMap(BaseModel):
    word: str
    token_positions: list[int]
    attention_share: float = Field(..., description="Mean attention probability the word receives")
    heatmap_base64: str
    overlay_base64: str


class AttentionMapResponse(BaseModel):
    image_base64: str
    seed: int
    maps: list[WordMap]
    layers_recorded: list[str]
    performance_ms: float


class AblationRequest(BaseModel):
    base_request: Text2ImageRequest
    mode: Literal["remove_word", "mask_embedding"] = Field(
        default="remove_word",
        description="remove_word: drop the word from the prompt (any model); mask_embedding: replace its token "
        "embeddings with the empty prompt's (SD 1.x/SDXL)",
    )
    words: list[str] | None = Field(
        default=None, description="Words to ablate (default: content words of the prompt)"
    )
    max_words: int = Field(default=12, ge=1, le=40)
    feature_model: str | None = Field(
        default=None,
        description="Vision model for distances (default: DINOv3 ViT-S/16, falls back to DINOv2)",
    )


class AblationResult(BaseModel):
    word: str
    ablated_prompt: str | None = None
    global_distance: float = Field(
        ..., description="1 - cosine similarity of the global (CLS) features"
    )
    patch_distance: float = Field(..., description="Mean per-patch feature distance")
    heatmap_base64: str
    overlay_base64: str
    ablated_image_base64: str


class AblationResponse(BaseModel):
    base_image_base64: str
    seed: int
    mode: str
    feature_model: str
    feature_note: str | None = None
    results: list[AblationResult]
    performance_ms: float


class ConceptAttentionRequest(BaseModel):
    base_request: Text2ImageRequest
    concepts: list[str] | None = Field(
        default=None,
        description="Concept words to locate (they need not occur in the prompt; single words work best). "
        "Default: the prompt's content words plus 'background'",
    )
    blocks: str | None = Field(
        default=None,
        description="Double-stream blocks to average, e.g. '9-18', '12,15,18' or 'all' "
        "(default: the deeper half)",
    )
    start: float = Field(default=0.0, ge=0, le=1, description="First step to record (fraction)")
    end: float = Field(
        default=1.0, ge=0, le=1, description="Stop recording at this fraction of the steps"
    )


class ConceptMap(BaseModel):
    concept: str
    color: str = Field(..., description="Colour of this concept in the segmentation image")
    area: float = Field(..., description="Fraction of image patches where this concept wins")
    mean_probability: float = Field(..., description="Mean concept probability over the image")
    heatmap_base64: str
    overlay_base64: str


class ConceptAttentionResponse(BaseModel):
    image_base64: str
    seed: int
    segmentation_base64: str = Field(
        ..., description="Image tinted by the winning concept per patch"
    )
    concepts: list[ConceptMap]
    blocks_recorded: list[int]
    num_blocks: int = Field(..., description="Double-stream blocks in this model")
    steps_recorded: int
    performance_ms: float


# ----------------------------------------------------------------- quantization fidelity
class QuantReportRequest(BaseModel):
    base_request: Text2ImageRequest = Field(
        ..., description="Settings to render (its quantization is replaced per variant)"
    )
    variants: list[str] = Field(
        ...,
        min_length=1,
        max_length=4,
        description="Quantizations to test, e.g. ['torchao-int8', 'bnb-4bit', 'gguf:<file>']",
    )
    reference: str = Field(default="none", description="What the variants are compared with")
    num_seeds: int = Field(
        default=3, ge=2, le=8, description="Seeds per variant (seed, seed+1, ...)"
    )
    taylor: bool = Field(
        default=True, description="Also compare ∂image/∂guidance (do Lab analyses still agree?)"
    )
    feature_model: str | None = Field(
        default=None,
        description="Vision model for the feature distances (default: DINOv3 ViT-S/16, DINOv2 small)",
    )


class QuantVariantReport(BaseModel):
    quantization: str
    label: str
    error: str | None = None
    weights_mb: dict[str, float] = Field(default_factory=dict)
    denoiser_mb: float | None = None
    load_seconds: float | None = None
    seconds_per_image: float | None = None
    peak_memory_mb: float | None = Field(default=None, description="CUDA peak while rendering")
    psnr: float | None = Field(
        default=None, description="dB against the reference (higher: closer)"
    )
    ssim: float | None = None
    mean_abs_diff: float | None = Field(default=None, description="0..255 per channel")
    feature_distance: float | None = Field(
        default=None, description="Mean DINO patch cosine distance to the reference"
    )
    relative_change: float | None = Field(
        default=None,
        description="feature_distance divided by the distance between two reference seeds: "
        "0 = identical, 1 = as different as a new seed",
    )
    taylor_cosine: float | None = Field(
        default=None, description="Cosine similarity of ∂image/∂w with the reference's"
    )
    taylor_method: str | None = None
    verdict: str = ""
    strip_base64: str | None = Field(
        default=None, description="Per seed: reference | variant | difference"
    )


class QuantReportResponse(BaseModel):
    model_id: str
    seeds: list[int]
    reference: str
    seed_spread: float | None = Field(
        default=None, description="Mean DINO distance between reference images of different seeds"
    )
    feature_model: str | None = None
    feature_note: str | None = None
    variants: list[QuantVariantReport] = Field(..., description="The reference first")
    image_base64: str = Field(
        ..., description="Overview: one row per quantization, one column per seed"
    )
    summary: str
    performance_ms: float


# ----------------------------------------------------------------- explorer
class ExploreOp(BaseModel):
    """One step on an exploration path: the region is opened again at `step` and denoised
    again (new noise, maybe another prompt); everything outside it is kept."""

    step: int = Field(..., ge=0, description="Step (of this render's steps) to branch at")
    mask_base64: str | None = Field(
        default=None, description="PNG, white (or opaque) = the region; null = the whole image"
    )
    kind: Literal["seed", "prompt", "mix", "lora", "redraw"] = Field(
        default="seed",
        description="redraw: made by another model (POST /lab/fix/redraw); it opens as a "
        "picture instead of extending the path",
    )
    seed: int = Field(..., ge=0, description="Seed of the fresh noise in the region")
    prompt: str | None = Field(default=None, description="Prompt while branching (null: base)")
    mix_prompt: str | None = Field(
        default=None, description="Blend the prompt's embeddings with this prompt's"
    )
    mix_weight: float = Field(default=0.5, ge=0, le=1)
    lora_weight: float | None = Field(
        default=None, description="Weight of the (first) LoRA while branching (null: as set)"
    )
    lock_low: int | None = Field(
        default=None,
        ge=2,
        le=16,
        description="Keep the region's coarse structure: below 1/lock_low of the latent "
        "resolution it stays the parent's; only finer detail is new (zoom, deblur)",
    )
    guidance_inside: float | None = Field(
        default=None,
        ge=0,
        le=30,
        description="Spatial guidance: CFG inside the region (models with CFG: SD 1.x, SDXL, "
        "SD 3.x, FLUX.3 base, true CFG); None = the render's",
    )
    guidance_outside: float | None = Field(
        default=None, ge=0, le=30, description="Spatial guidance: CFG outside the region"
    )
    label: str | None = None


class ExploreBase(BaseModel):
    base_request: Text2ImageRequest = Field(..., description="The render to explore")
    init_image_base64: str | None = Field(
        default=None, description="Explore an image-to-image render: its input image"
    )
    source_image_base64: str | None = Field(
        default=None,
        description="Explore this picture instead of rendering base_request (any image: "
        "a photo, an upload, a relit or imported image). base_request gives the model, prompt, "
        "size, steps, sampler and seed (the noise). Branches keep its pixels outside the region.",
    )
    strength: float | None = Field(default=None, gt=0, le=1, description="Its strength")
    path: list[ExploreOp] = Field(
        default_factory=list, description="Branches taken so far, in order"
    )


class ExploreStartRequest(ExploreBase):
    frames: int = Field(default=8, ge=2, le=16, description="Denoised estimates to show")


class ExploreFrame(BaseModel):
    step: int
    sigma: float
    image_base64: str = Field(..., description="What the model predicted at this step")
    still_changing_base64: str = Field(
        ..., description="Where that prediction still changes before the end (free estimate)"
    )
    still_changing: float = Field(..., description="Mean of that map, 1 at the first frame")


class ExploreStartResponse(BaseModel):
    image_base64: str
    seed: int
    steps: int = Field(..., description="Steps of this render (branch steps are 0..steps-1)")
    scheduler: str
    prompt: str = Field(..., description="The prompt in effect after the path")
    frames: list[ExploreFrame]
    settle_map_base64: str | None = Field(
        default=None,
        description="Settle-time map: the step after which each place stops changing "
        "(dark = settled early, bright = late), on the run's own 0..steps scale",
    )
    settle_overlay_base64: str | None = Field(default=None, description="The same over the image")
    settled: list[float] = Field(
        default_factory=list,
        description="Share of the image settled after each step (index = step)",
    )
    settle_median: float | None = Field(
        default=None, description="Step by which half of the image has settled"
    )
    note: str | None = None
    performance_ms: float


class ExploreMapRequest(ExploreBase):
    mask_base64: str | None = Field(default=None, description="The region (null: whole image)")
    steps: list[int] | None = Field(default=None, description="Steps to test (default: spread)")
    num_steps: int = Field(default=6, ge=2, le=12)
    branches: int = Field(default=3, ge=1, le=8, description="New seeds per step")
    seed: int | None = Field(default=None, description="First branch seed (default: seed + 1000)")
    feature_model: str | None = None


class ExploreMapPoint(BaseModel):
    step: int
    sigma: float
    change: float = Field(
        ..., description="How much the region changed, relative to a completely new region (step 0)"
    )
    distance: float = Field(..., description="Mean distance of the branches from the image")
    spread: float = Field(..., description="Standard deviation of that distance over branches")
    estimate: float | None = Field(
        default=None, description="The free estimate from the render itself (same scale)"
    )
    images_base64: list[str] = Field(..., description="Thumbnails of the branches")
    heatmap_base64: str = Field(..., description="Where the branches differed")


class ExploreMapResponse(BaseModel):
    image_base64: str = Field(..., description="Overview: one row per step")
    reference_image_base64: str
    seed: int
    points: list[ExploreMapPoint]
    window: list[float] | None = Field(
        default=None, description="Steps where the change falls from 0.8 to 0.2 (interpolated)"
    )
    suggested: dict[str, int] = Field(
        default_factory=dict, description="Steps for 'big' changes, 'variations' and 'details'"
    )
    estimate_error: float | None = Field(
        default=None, description="Mean |estimate - change| over the steps"
    )
    estimate_correlation: float | None = Field(
        default=None, description="Spatial correlation of the free map with the measured one"
    )
    metric: str = Field(..., description="'dino' (feature patches) or 'pixels'")
    feature_model: str | None = None
    feature_note: str | None = None
    summary: str
    performance_ms: float


class ExploreTokensRequest(ExploreBase):
    mask_base64: str | None = None
    method: Literal["auto", "attention", "ablation"] = Field(
        default="auto",
        description="attention: one render (cross-attention or ConceptAttention); "
        "ablation: one render per word (any model)",
    )
    max_words: int = Field(default=8, ge=1, le=20)
    alternatives: int = Field(default=6, ge=0, le=20)
    feature_model: str | None = None


class TokenSuggestion(BaseModel):
    word: str
    score: float = Field(..., description="0..1, how much the word acts in the region")
    strength: float = Field(..., description="Its attention (or ablation change) in the region")
    lift: float = Field(..., description="How concentrated it is in the region (1 = evenly spread)")
    alternatives: list[str] = Field(default_factory=list)
    overlay_base64: str | None = None


class ExploreTokensResponse(BaseModel):
    image_base64: str
    prompt: str
    method: str
    words: list[TokenSuggestion]
    note: str | None = None
    performance_ms: float


class ExploreBranchSpec(BaseModel):
    kind: Literal["seed", "prompt", "mix", "lora"] = "seed"
    seed: int | None = Field(default=None, description="Default: a new seed per branch")
    prompt: str | None = None
    mix_prompt: str | None = None
    mix_weight: float = Field(default=0.5, ge=0, le=1)
    lora_weight: float | None = None
    label: str | None = None


class ExploreBranchesRequest(ExploreBase):
    mask_base64: str | None = None
    step: int = Field(..., ge=0)
    branches: list[ExploreBranchSpec] = Field(..., min_length=1, max_length=12)
    lock_low: int | None = Field(
        default=None,
        ge=2,
        le=16,
        description="Every branch keeps the region's coarse structure (below 1/lock_low of the "
        "latent resolution); only finer detail is new",
    )
    guidance_inside: float | None = Field(default=None, ge=0, le=30)
    guidance_outside: float | None = Field(default=None, ge=0, le=30)
    feature_model: str | None = None


class ExploreBranch(BaseModel):
    label: str
    op: ExploreOp = Field(..., description="Append it to the path to continue from this branch")
    image_base64: str
    parameters: dict = Field(..., description="Saved with the image (gallery, PNG metadata)")
    change: float | None = Field(default=None, description="Distance from the image in the region")
    outside_change: float | None = Field(default=None, description="Distance outside the region")
    sharpness: float | None = Field(
        default=None,
        description="Fine detail in the region compared with the image (ratio of Laplacian "
        "std; a flat region counts as 2 levels): above 1 sharper, below 1 softer",
    )
    seam: float | None = Field(
        default=None,
        description="Edges along the region's border compared with edges just beside it: "
        "about 1 = no visible seam, above 1.5 a visible one",
    )


class ExploreBranchesResponse(BaseModel):
    reference_image_base64: str
    seed: int
    step: int
    sigma: float
    branches: list[ExploreBranch]
    metric: str
    feature_note: str | None = None
    performance_ms: float


class EmbedRequest(BaseModel):
    """Embeddings for other apps' metrics (POST /lab/embed)."""

    images: list[str] = Field(
        default_factory=list,
        max_length=64,
        description="Base64 PNG, JPEG or WEBP images (data: URLs work)",
    )
    output_ids: list[int] = Field(
        default_factory=list, max_length=256, description="Gallery images, after `images`"
    )
    texts: list[Annotated[str, Field(max_length=2000)]] = Field(
        default_factory=list,
        max_length=256,
        description="Texts to embed in the same space (needs a CLIP or SigLIP model)",
    )
    feature_model: str | None = Field(
        default=None,
        description="A vision model (folder name or Hub id): DINO for images only (default: "
        "the Lab's DINOv3/DINOv2), CLIP or SigLIP for images and texts",
    )
    spatial: int | None = Field(
        default=None,
        ge=1,
        le=14,
        description="DINO only: also the patch features pooled to a spatial x spatial grid, one "
        "L2-normalized vector per cell (row by row): compares what is where, not only what",
    )


class EmbedResponse(BaseModel):
    model: str
    kind: Literal["dino", "clip"]
    dim: int
    image_embeddings: list[list[float]] = Field(
        ..., description="L2-normalized, in request order (images, then output_ids)"
    )
    text_embeddings: list[list[float]] | None = None
    spatial_embeddings: list[list[list[float]]] | None = Field(
        default=None, description="Per image: spatial² cells (row by row) x dim, with `spatial`"
    )
    note: str | None = None


# ----------------------------------------------------------------- style check
StylePosition = Literal["template", "before", "after", "chunk", "blocks"]


class StyleCheckRequest(BaseModel):
    base_request: Text2ImageRequest = Field(
        ..., description="Settings to render (its styles are replaced per variant)"
    )
    styles: list[str] = Field(..., min_length=1, max_length=16, description="Style names")
    positions: list[StylePosition] = Field(
        default_factory=lambda: ["template"], min_length=1, max_length=4
    )
    style_starts: list[Annotated[float, Field(ge=0.0, lt=1.0)]] = Field(
        default_factory=lambda: [0.0],
        min_length=1,
        max_length=4,
        description="Fractions of the steps from which the styles apply",
    )
    num_seeds: int = Field(default=2, ge=1, le=4, description="Seeds (seed, seed+1, ...)")
    feature_model: str | None = Field(
        default=None, description="DINO model for style strength (default: DINOv3/DINOv2)"
    )
    clip_model: str | None = Field(
        default=None,
        description=(
            "CLIP or SigLIP model for 'content kept' (default: the first one installed in the "
            "vision folder; 'none' skips it)"
        ),
    )


class StyleCheckCell(BaseModel):
    style: str | None  # None: the unstyled image
    position: str | None = None
    start: float | None = None
    seed: int
    image_base64: str
    parameters: dict


class StyleCheckRow(BaseModel):
    style: str
    position: str
    start: float
    strength: float = Field(..., description="Mean DINO distance to the unstyled image")
    strength_rel: float | None = Field(
        default=None, description="strength / distance between unstyled seeds (1 = a new seed)"
    )
    content: float | None = Field(
        default=None, description="Mean CLIP similarity of the images with the unstyled prompt"
    )
    content_rel: float | None = Field(
        default=None, description="content / the unstyled images' (1 = kept as well)"
    )
    consistency: float | None = Field(
        default=None, description="Mean DINO similarity between the style's images across seeds"
    )
    tokens: int | None = None
    chunks: int | None = None
    notes: list[str] = Field(default_factory=list)
    cells: list[int] = Field(default_factory=list, description="Indexes into cells, by seed")


class StyleCheckResponse(BaseModel):
    model_id: str
    prompt: str
    seeds: list[int]
    feature_model: str
    clip_model: str | None = None
    seed_distance: float | None = Field(
        default=None, description="Mean DINO distance between the unstyled images of two seeds"
    )
    baseline_content: float | None = None
    baseline_consistency: float | None = None
    baseline: list[int] = Field(default_factory=list, description="Unstyled cells, by seed")
    rows: list[StyleCheckRow]
    cells: list[StyleCheckCell]
    image_base64: str = Field(..., description="Contact sheet: unstyled row, then each variant")
    notes: list[str] = Field(default_factory=list)
    elapsed_s: float


# --------------------------------------------------------------------------- analysis maps
SweepParameter = Literal[
    "guidance_scale", "num_inference_steps", "lora_weight", "word_weight", "style_start"
]


class SensitivityRequest(BaseModel):
    base_request: Text2ImageRequest
    parameter: SweepParameter = Field(
        default="guidance_scale",
        description="What to sweep: CFG, steps, the weight of a LoRA or of a word, or where the "
        "styles start (style_start, needs base_request.styles)",
    )
    values: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=16,
        description="Values to render, in order (default: a range for the parameter)",
    )
    lora_index: int = Field(default=0, ge=0, description="lora_weight: which LoRA of base_request")
    word: str | None = Field(default=None, description="word_weight: the word (or phrase)")
    feature_model: str | None = Field(
        default=None, description="Vision model for structural change (default: installed DINO)"
    )


class SweepRender(BaseModel):
    value: float
    image_base64: str
    parameters: dict
    drift: float = Field(..., description="Mean pixel difference from the reference render (0–255)")
    feature_drift: float | None = Field(
        default=None, description="DINO distance from the reference render (0 = same)"
    )


class SweepPair(BaseModel):
    low: float
    high: float
    rate: float = Field(..., description="Mean pixel change per unit of the parameter (0–255)")
    feature_rate: float | None = Field(
        default=None, description="DINO distance per unit (structure and content)"
    )
    jump: bool = Field(..., description="Change far above the sweep's median (≥ 2×)")
    map_base64: str = Field(..., description="Where it changed (one scale for the whole sweep)")


class SensitivityResponse(BaseModel):
    parameter: str
    label: str
    seed: int
    reference_value: float
    renders: list[SweepRender]
    pairs: list[SweepPair]
    summary: str
    feature_model: str | None = None
    notes: list[str] = Field(default_factory=list)
    performance_ms: float


class VarianceRequest(ExploreBase):
    at: list[float] = Field(
        default_factory=lambda: [0.0],
        min_length=1,
        max_length=6,
        description="Where to branch, as a fraction of the run: 0 = new seeds (seed variance), "
        "0.3 = keep the first 30 % of the steps (uncertainty from there)",
    )
    branches: int = Field(default=8, ge=2, le=16, description="New noises per point")
    seed: int | None = Field(default=None, description="First branch seed (default: seed + 1000)")
    feature_model: str | None = None


class VariancePoint(BaseModel):
    step: int
    fraction: float
    spread: float = Field(..., description="Mean per-pixel standard deviation (0–255)")
    feature_spread: float | None = Field(
        default=None, description="Mean DINO distance of the branches from the image"
    )
    map_base64: str = Field(..., description="Per-pixel std across the branches (shared scale)")
    overlay_base64: str
    feature_map_base64: str | None = Field(
        default=None, description="Where the content differs (DINO patches), over the image"
    )
    mean_image_base64: str = Field(..., description="The average of the branches and the image")
    images_base64: list[str] = Field(..., description="Thumbnails of the branches")


class VarianceResponse(BaseModel):
    image_base64: str
    seed: int
    steps: int
    points: list[VariancePoint]
    summary: str
    feature_model: str | None = None
    note: str | None = None
    performance_ms: float


class GuidanceMapRequest(BaseModel):
    base_request: Text2ImageRequest


class GuidancePhase(BaseModel):
    name: str
    steps: list[int]
    map_base64: str = Field(..., description="Mean |conditional − unconditional| in this phase")


class GuidanceMapResponse(BaseModel):
    image_base64: str
    seed: int
    method: str = Field(..., description="batched (one call per step) or two calls (true CFG)")
    map_base64: str = Field(
        ..., description="Total push of guidance on the predicted image: Σ σ·w·|cond − uncond|"
    )
    overlay_base64: str
    phases: list[GuidancePhase]
    push: list[float] = Field(..., description="Push per step (share of the total)")
    disagreement: list[float] = Field(..., description="Mean |cond − uncond| per step")
    summary: str
    performance_ms: float


# --------------------------------------------------------------------------- zoom in (fixer)
class FixZoomRequest(BaseModel):
    image_base64: str = Field(..., description="The image to zoom into (PNG or JPEG, base64)")
    mask_base64: str = Field(..., description="The region (white or opaque), PNG")
    context: float = Field(
        default=0.5, ge=0, le=2, description="Margin around the region, as a share of its size"
    )
    size: int = Field(
        default=1024,
        ge=64,
        le=2048,
        description="Longer side of the zoomed crop: the model's size",
    )
    max_factor: float = Field(default=4.0, ge=1, le=8)


class FixZoomResponse(BaseModel):
    image_base64: str = Field(..., description="The crop, upscaled (PNG)")
    mask_base64: str = Field(..., description="The region in the crop (PNG data URL)")
    box: list[int] = Field(..., description="x0, y0, x1, y1 of the crop in the image")
    factor: float
    width: int
    height: int


class FixPasteRequest(BaseModel):
    image_base64: str = Field(..., description="The image to paste into")
    patch_base64: str = Field(..., description="The fixed crop, at any size (it is fitted to box)")
    box: list[int] = Field(..., min_length=4, max_length=4)
    mask_base64: str | None = Field(
        default=None, description="The region in the image; only it changes (None: the whole box)"
    )
    feather: int = Field(default=8, ge=0, le=64)
    match_colour: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description="Remove the patch's broad colour and brightness shift (its blurred difference "
        "from the image); new detail stays",
    )
    base_request: dict | None = Field(default=None, description="Settings saved with the result")
    label: str | None = None


class FixPasteResponse(BaseModel):
    image_base64: str
    width: int
    height: int
    change: float = Field(..., description="Mean change in the region, 0–255")
    sharpness: float | None = Field(default=None, description="As ExploreBranch.sharpness")
    parameters: dict = Field(..., description="Saved with the image")


class FixUpscaleRequest(BaseModel):
    base_request: Text2ImageRequest = Field(
        ..., description="Model, prompt, steps, sampler and seed; its size is the tile size"
    )
    image_base64: str
    factor: float = Field(default=2.0, ge=1, le=4)
    overlap: int = Field(default=64, ge=16, le=512, description="Pixels shared by neighbour tiles")
    step: int | None = Field(
        default=None, ge=0, description="Branch every tile from this step (default: 55 % in)"
    )
    lock_low: int | None = Field(
        default=4, ge=2, le=16, description="Keep each tile's coarse structure (as the Explorer)"
    )


class FixUpscaleResponse(BaseModel):
    image_base64: str
    width: int
    height: int
    tiles: int
    step: int
    seed: int
    parameters: dict
    performance_ms: float


class FixCanvasRequest(BaseModel):
    image_base64: str
    move: Literal["pan", "out"] = Field(..., description="pan: shift the view; out: zoom out")
    dx: float = Field(default=0, ge=-0.75, le=0.75, description="Pan right (+) or left, × width")
    dy: float = Field(default=0, ge=-0.75, le=0.75, description="Pan down (+) or up, × height")
    factor: float = Field(
        default=1.5, ge=1.1, le=4, description="Zoom out: the view grows this much"
    )
    ring: int = Field(
        default=16, ge=0, le=128, description="Pixels of the kept part redrawn along the seam"
    )


class FixCanvasResponse(BaseModel):
    image_base64: str = Field(..., description="The new view: the kept part, the rest pre-filled")
    mask_base64: str = Field(..., description="What to generate: the new part and the ring")
    known: list[int] = Field(..., description="x0, y0, x1, y1 of the kept part in the view")
    width: int
    height: int


# --------------------------------------------------------------------------- refocus
class RefocusRequest(BaseModel):
    image_base64: str
    mask_base64: str | None = Field(
        default=None, description="What should be in focus (its depth is the focal plane)"
    )
    focus: float | None = Field(
        default=None, ge=0, le=1, description="Focal plane as nearness (1 = nearest); overrides"
    )
    aperture: float = Field(
        default=12, ge=0, le=64, description="Largest blur diameter, px per 512 px of the picture"
    )
    depth_of_field: float = Field(
        default=0.08, ge=0, le=0.9, description="Nearness range around the focus that stays sharp"
    )
    use_depth: bool = Field(default=True, description="Use a depth model when one is installed")
    depth_model: str | None = None
    depth_base64: str | None = Field(
        default=None,
        description="Use this depth instead of a model: grey, white = near (a PBR height map "
        "of a texture seen from above)",
    )
    depth_label: str | None = Field(default=None, description="What the given depth is")


class RefocusResponse(BaseModel):
    image_base64: str
    width: int
    height: int
    focus: float
    depth_base64: str = Field(..., description="Nearness (white = near), or the region's stand-in")
    depth_model: str | None = None
    in_focus_mask_base64: str | None = Field(
        default=None, description="Newly in focus but soft in the picture: deblur there"
    )
    revealed_mask_base64: str | None = Field(
        default=None, description="Behind blurred foreground edges: background to redraw"
    )
    sharpness: float
    note: str | None = None
    parameters: dict
    performance_ms: float


# --------------------------------------------------------------------------- detect, auto fix
class DetectRequest(BaseModel):
    image_base64: str
    targets: list[str] = Field(
        default_factory=lambda: ["faces", "eyes", "hands"],
        min_length=1,
        max_length=12,
        description="faces, eyes, hands, text, or any phrase ('a cat', 'a watch')",
    )
    detector: str | None = Field(
        default=None, description="An installed detector (default: the first)"
    )
    threshold: float = Field(default=0.2, ge=0, le=1)
    overlap: float = Field(default=0.4, gt=0, le=1, description="Boxes overlapping more are one")
    max_regions: int = Field(default=8, ge=1, le=32)
    min_size: int = Field(default=12, ge=1, description="Smaller boxes are dropped (px)")
    grow: float = Field(default=0.15, ge=0, le=1, description="The region around a box, × its size")


class DetectedRegion(BaseModel):
    label: str
    score: float
    box: list[float] = Field(..., description="x0, y0, x1, y1 in the image")
    phrase: str | None = None
    mask_base64: str | None = Field(default=None, description="The region (rectangle, PNG)")


class DetectResponse(BaseModel):
    regions: list[DetectedRegion]
    detector: str
    width: int
    height: int


class FixAutoRegion(BaseModel):
    mask_base64: str
    label: str | None = None
    prompt: str | None = Field(default=None, description="Asked for in the region first")


class FixAutoRequest(BaseModel):
    base_request: Text2ImageRequest = Field(..., description="Model, prompt, steps, sampler, seed")
    image_base64: str
    regions: list[FixAutoRegion] = Field(
        default_factory=list, description="What to fix; empty: what the detector finds"
    )
    find: list[str] = Field(default_factory=lambda: ["faces", "eyes", "hands"])
    detector: str | None = None
    threshold: float = Field(default=0.2, ge=0, le=1)
    candidates: int = Field(default=4, ge=1, le=12)
    step_fraction: float = Field(default=0.45, ge=0, le=0.95, description="Branch from here")
    lock_low: int | None = Field(default=4, ge=2, le=16)
    context: float = Field(default=0.5, ge=0, le=2)
    max_regions: int = Field(default=6, ge=1, le=16)
    redraw_model: str | None = Field(
        default=None,
        description="Candidates from another model (an inpainting or edit model, "
        "POST /lab/fix/redraw) instead of the Explorer's branches",
    )
    redraw_strength: float = Field(
        default=0.6, gt=0, le=1, description="With redraw_model: how much of the region is new"
    )


class FixCandidate(BaseModel):
    score: float
    detail: float
    identity: float = Field(
        ..., description="Mean broad change in the region, 0–255 (lower keeps it)"
    )
    seam: float | None = None
    image_base64: str | None = Field(default=None, description="Small preview (the chosen one)")


class FixAutoRegionResult(BaseModel):
    label: str | None
    box: list[int]
    factor: float
    chosen: int
    candidates: list[FixCandidate]


class FixAutoResponse(BaseModel):
    image_base64: str
    width: int
    height: int
    regions: list[FixAutoRegionResult]
    detector: str | None = None
    seed: int
    parameters: dict
    performance_ms: float


# ----------------------------------------------------------------- redraw with another model
class RedrawModel(BaseModel):
    model_id: str
    pipeline: str | None
    engine: Literal["inpaint", "edit"] | None = Field(
        description="What auto uses: inpaint (the region, from a mask) or edit (an "
        "instruction; the whole image redrawn, only the region kept); None = can't redraw"
    )
    inpaint: bool
    edit: bool
    dedicated: bool = Field(description="An inpainting model (FLUX.1 Fill, SD/SDXL inpainting)")
    note: str


class RedrawRequest(BaseModel):
    """Redraw the marked region with another model; candidates come back as branches."""

    image_base64: str
    mask_base64: str = Field(..., description="PNG, white = the region to redraw")
    model_id: str = Field(..., description="Any installed model (GET /lab/redraw-models)")
    prompt: str = Field(
        default="",
        max_length=4000,
        description="Inpaint: what the region shows. Edit: the instruction (empty: redraw "
        "the area with natural detail, keep the rest)",
    )
    negative_prompt: str | None = Field(default=None, max_length=4000)
    mode: Literal["auto", "inpaint", "edit"] = "auto"
    candidates: int = Field(default=4, ge=1, le=8)
    seed: int | None = Field(default=None, ge=0)
    steps: int | None = Field(default=None, ge=1, le=150, description="None: the model's")
    guidance: float | None = Field(default=None, ge=0, le=30, description="None: the model's")
    strength: float = Field(
        default=1.0, gt=0, le=1, description="Inpaint: 1 = all new; lower keeps the region's look"
    )
    size: int | None = Field(
        default=None,
        ge=64,
        le=2048,
        description="Longer side to redraw at; None = the model's (catalog, then family)",
    )
    feather: int = Field(default=8, ge=0, le=64, description="Soft edge inside the region (px)")
    quantization: str | None = None


class FixOrbitRequest(BaseModel):
    """A slight view rotation by depth: near pixels move against far ones around the focal
    plane; what was hidden is marked to draw."""

    image_base64: str
    yaw: float = Field(default=0, ge=-20, le=20, description="Degrees; + turns the view right")
    pitch: float = Field(default=0, ge=-20, le=20, description="Degrees; + tilts the view up")
    depth_base64: str | None = Field(
        default=None, description="Grey, white = near (a PBR height map); else a depth model"
    )
    depth_label: str | None = None
    depth_model: str | None = Field(default=None, description="An installed depth model")
    focus: float | None = Field(
        default=None, ge=0, le=1, description="Nearness that stays in place (default: median)"
    )
    parallax: float = Field(
        default=1.0,
        gt=0,
        le=4,
        description="Depth relief: 1 = the depth's range is half the picture",
    )
    ring: int = Field(default=6, ge=0, le=64, description="Kept pixels redrawn along each hole")


class FixOrbitResponse(BaseModel):
    image_base64: str = Field(..., description="The new view, holes pre-filled")
    mask_base64: str = Field(..., description="What to draw: the holes and a ring around them")
    width: int
    height: int
    depth_base64: str = Field(..., description="The nearness used (white = near)")
    view_depth_base64: str = Field(
        ..., description="The nearness of the new view (moved with it): for the next turn"
    )
    depth_model: str | None = None
    holes: float = Field(..., description="Share of the picture that was hidden before")
    max_shift: float = Field(..., description="Largest pixel shift")


class FixRollRequest(BaseModel):
    """A seamless texture shifted by half: its wrap edges meet in the middle, where they can be
    seen and redrawn; shifting again puts it back."""

    image_base64: str
    x: bool = Field(default=True, description="Shift left–right (the left–right seam)")
    y: bool = Field(default=True, description="Shift top–bottom")
    band: int | None = Field(
        default=None,
        ge=2,
        le=256,
        description="Width of the marked seam band (px); None = 1/24 of the side",
    )
    mark: bool = Field(default=True, description="Return the seams as a region to draw")


class FixRollResponse(BaseModel):
    image_base64: str
    mask_base64: str | None = None
    width: int
    height: int
    seams: dict[str, float] = Field(
        ...,
        description="The input's seam scores, x and y: the jump across the wrap edge "
        "against an ordinary step (1 = no seam, above 1.3 visible)",
    )
