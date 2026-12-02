# tests/conftest.py
"""Shared fixtures. All tests run offline, on CPU, in a temporary workspace."""

import os
import sys
import tempfile
from pathlib import Path

# Isolate every path BEFORE gradient is imported (config is read at import time).
_WORKSPACE = Path(tempfile.mkdtemp(prefix="gradient-tests-"))
os.environ["GRADIENT_MODEL_DIR"] = str(_WORKSPACE / "models")
os.environ["GRADIENT_DATA_DIR"] = str(_WORKSPACE / "data")
os.environ["GRADIENT_OUTPUTS_DIR"] = str(_WORKSPACE / "experiments")
os.environ["GRADIENT_DEVICE"] = "cpu"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    os.environ.pop(var, None)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
from helpers import build_tiny_sd  # noqa: E402


@pytest.fixture(scope="session")
def workspace() -> Path:
    return _WORKSPACE


@pytest.fixture(scope="session")
def tiny_sd_source(workspace: Path) -> Path:
    """A tiny random SD pipeline built once per session (outside the models dir)."""
    return build_tiny_sd(workspace / "sources" / "tiny-sd")


@pytest.fixture(scope="session")
def tiny_sd(workspace: Path, tiny_sd_source: Path) -> str:
    """The tiny pipeline installed into the models dir; returns its model_id."""
    import shutil

    target = workspace / "models" / "diffusers" / "tiny-sd"
    if not target.exists():
        shutil.copytree(tiny_sd_source, target)
    return "tiny-sd"


def _installed(workspace: Path, name: str, builder) -> str:
    target = workspace / "models" / "diffusers" / name
    if not target.exists():
        builder(target)
    return name


@pytest.fixture(scope="session")
def tiny_flux(workspace: Path) -> str:
    """Tiny random FLUX.1 pipeline (4 double-stream blocks)."""
    from helpers import build_tiny_flux

    return _installed(workspace, "tiny-flux", build_tiny_flux)


@pytest.fixture(scope="session")
def tiny_kontext(workspace: Path, tiny_flux: str) -> str:
    """The tiny FLUX.1 weights as a FLUX.1 Kontext model (same components, an edit pipeline)."""
    import json
    import shutil

    source = workspace / "models" / "diffusers" / tiny_flux
    target = workspace / "models" / "diffusers" / "tiny-kontext"
    if not target.exists():
        shutil.copytree(source, target)
        index = json.loads((target / "model_index.json").read_text())
        index["_class_name"] = "FluxKontextPipeline"
        (target / "model_index.json").write_text(json.dumps(index))
    return "tiny-kontext"


@pytest.fixture(scope="session")
def tiny_sd3(workspace: Path) -> str:
    """Tiny random SD3.5-style pipeline (3 joint blocks, QK-norm, one dual-attention block)."""
    from helpers import build_tiny_sd3

    return _installed(workspace, "tiny-sd3", build_tiny_sd3)


@pytest.fixture(scope="session")
def tiny_sdxl(workspace: Path) -> str:
    """Tiny random SDXL pipeline (two CLIP text encoders)."""
    from helpers import build_tiny_sdxl

    return _installed(workspace, "tiny-sdxl", build_tiny_sdxl)


@pytest.fixture(scope="session")
def tiny_flux2(workspace: Path) -> str:
    """Tiny random FLUX.2 [klein] pipeline (Qwen3 text encoder, 3 double-stream blocks)."""
    from helpers import build_tiny_flux2_klein

    return _installed(workspace, "tiny-flux2", build_tiny_flux2_klein)


@pytest.fixture(scope="session")
def tiny_flux3(workspace: Path) -> str:
    """Tiny random FLUX.3 [klein] modular checkpoint, step-distilled (flow-map transformer)."""
    from helpers import build_tiny_flux3

    return _installed(workspace, "tiny-flux3", build_tiny_flux3)


@pytest.fixture(scope="session")
def tiny_flux3_base(workspace: Path) -> str:
    """Tiny random FLUX.3 [klein] base checkpoint (CFG through a guider)."""
    from functools import partial

    from helpers import build_tiny_flux3

    return _installed(workspace, "tiny-flux3-base", partial(build_tiny_flux3, distilled=False))


@pytest.fixture(scope="session")
def fake_hub():
    from fake_hub import FakeHub

    hub = FakeHub().start()
    old = os.environ.get("HF_ENDPOINT")
    os.environ["HF_ENDPOINT"] = hub.url
    yield hub
    hub.stop()
    if old is None:
        os.environ.pop("HF_ENDPOINT", None)
    else:
        os.environ["HF_ENDPOINT"] = old


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from gradient.api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def tiny_vision(workspace):
    """Tiny random DINOv2 and DINOv3 encoders in the vision folder."""
    import torch
    from transformers import Dinov2Config, Dinov2Model, DINOv3ViTConfig, DINOv3ViTModel

    root = workspace / "models" / "vision"
    torch.manual_seed(0)
    Dinov2Model(
        Dinov2Config(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            patch_size=14,
            image_size=56,
        )
    ).save_pretrained(root / "dinov2-tiny")
    DINOv3ViTModel(
        DINOv3ViTConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            patch_size=16,
            num_register_tokens=4,
        )
    ).save_pretrained(root / "dinov3-tiny")
    return ["dinov2-tiny", "dinov3-tiny"]


@pytest.fixture(scope="session")
def tiny_depth(workspace):
    """A tiny random Depth Anything model in the vision folder."""
    import torch
    from transformers import (
        DepthAnythingConfig,
        DepthAnythingForDepthEstimation,
        Dinov2Config,
        DPTImageProcessor,
    )

    target = workspace / "models" / "vision" / "depth-tiny"
    torch.manual_seed(0)
    backbone = Dinov2Config(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        intermediate_size=64,
        patch_size=14,
        image_size=56,
        out_features=["stage1", "stage2", "stage3", "stage4"],
        reshape_hidden_states=False,
    )
    config = DepthAnythingConfig(
        backbone_config=backbone,
        reassemble_hidden_size=32,
        patch_size=14,
        neck_hidden_sizes=[8, 16, 32, 32],
        fusion_hidden_size=16,
        head_hidden_size=8,
    )
    DepthAnythingForDepthEstimation(config).save_pretrained(target)
    DPTImageProcessor(
        size={"height": 56, "width": 56},
        keep_aspect_ratio=True,
        ensure_multiple_of=14,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    ).save_pretrained(target)
    return "depth-tiny"


@pytest.fixture(scope="session")
def tiny_da3(workspace):
    """Depth Anything 3 Small with random weights, saved as the Hub checkpoints are (the API
    wrapper's "model.*" keys, tied tensors once), in the vision folder. Built with the
    vendored network code."""
    import json

    import torch
    from safetensors.torch import save_file

    from gradient.ai.lab import depth

    target = workspace / "models" / "vision" / "zz-da3-small"  # sorts after depth-tiny
    if not (target / "model.safetensors").is_file():
        create_object, omegaconf = depth._vendored()
        torch.manual_seed(0)
        net = create_object(omegaconf.load(depth.DA3_CONFIGS / "da3-small.yaml")).eval()
        seen, state = set(), {}
        for k, v in net.state_dict().items():
            if v.data_ptr() not in seen:
                seen.add(v.data_ptr())
                state["model." + k] = v.contiguous()
        target.mkdir(parents=True, exist_ok=True)
        save_file(state, str(target / "model.safetensors"))
        (target / "config.json").write_text(json.dumps({"model_name": "da3-small"}))
    return "zz-da3-small"


@pytest.fixture(scope="session")
def tiny_detector(workspace):
    """A tiny random OWLv2 (zero-shot detector) with a byte-level tokenizer, in models/vision."""
    import json

    import torch
    from transformers import (
        CLIPTokenizer,
        Owlv2Config,
        Owlv2ForObjectDetection,
        Owlv2ImageProcessor,
        Owlv2Processor,
    )
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    target = workspace / "models" / "vision" / "owl-tiny"
    if not (target / "config.json").is_file():
        target.mkdir(parents=True, exist_ok=True)
        chars = list(bytes_to_unicode().values())
        vocab = {c: i for i, c in enumerate(chars)}
        for c in chars:
            vocab[c + "</w>"] = len(vocab)
        vocab["<|startoftext|>"] = len(vocab)
        vocab["<|endoftext|>"] = len(vocab)
        (target / "vocab.json").write_text(json.dumps(vocab))
        (target / "merges.txt").write_text("#version: 0.2\n")
        tokenizer = CLIPTokenizer(
            str(target / "vocab.json"), str(target / "merges.txt"), pad_token="!"
        )
        torch.manual_seed(0)
        config = Owlv2Config(
            text_config={
                "vocab_size": len(vocab),
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "max_position_embeddings": 16,
                "bos_token_id": vocab["<|startoftext|>"],
                "eos_token_id": vocab["<|endoftext|>"],
            },
            vision_config={
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "image_size": 64,
                "patch_size": 16,
            },
            projection_dim=32,
        )
        Owlv2ForObjectDetection(config).eval().save_pretrained(target)
        Owlv2Processor(
            image_processor=Owlv2ImageProcessor(size={"height": 64, "width": 64}),
            tokenizer=tokenizer,
        ).save_pretrained(target)
    return "owl-tiny"


@pytest.fixture(scope="session")
def tiny_marigold(workspace, tiny_sd_source):
    """Tiny random Marigold Normals and IID Appearance pipelines (tiny-sd's VAE, text encoder
    and tokenizer; UNets with the wider inputs) in models/vision."""
    import torch
    from diffusers import (
        AutoencoderKL,
        DDIMScheduler,
        MarigoldIntrinsicsPipeline,
        MarigoldNormalsPipeline,
        UNet2DConditionModel,
    )
    from transformers import CLIPTextModel, CLIPTokenizer

    src = tiny_sd_source
    names = {}
    for kind, targets in (("normals", 1), ("intrinsics", 2)):
        name = f"marigold-{kind}-tiny"
        target = workspace / "models" / "vision" / name
        names[kind] = name
        if (target / "model_index.json").is_file():
            continue
        torch.manual_seed(3)
        cfg = dict(UNet2DConditionModel.load_config(src / "unet"))
        cfg.update(in_channels=4 + 4 * targets, out_channels=4 * targets)
        parts = {
            "unet": UNet2DConditionModel.from_config(cfg),
            "vae": AutoencoderKL.from_pretrained(src / "vae"),
            "scheduler": DDIMScheduler(timestep_spacing="trailing", prediction_type="v_prediction"),
            "text_encoder": CLIPTextModel.from_pretrained(src / "text_encoder"),
            "tokenizer": CLIPTokenizer.from_pretrained(src / "tokenizer"),
        }
        if kind == "normals":
            pipe = MarigoldNormalsPipeline(
                **parts, prediction_type="normals", default_denoising_steps=2,
                default_processing_resolution=64,
            )  # fmt: skip
        else:
            pipe = MarigoldIntrinsicsPipeline(
                **parts,
                prediction_type="intrinsics",
                target_properties={
                    "target_names": ["albedo", "material"],
                    "albedo": {
                        "prediction_space": "linear",
                        "sub_target_names": [None, None, None],
                    },
                    "material": {
                        "prediction_space": "linear",
                        "sub_target_names": ["roughness", "metallicity", None],
                    },
                },
                default_denoising_steps=2,
                default_processing_resolution=64,
            )
        pipe.save_pretrained(target)
    return names
