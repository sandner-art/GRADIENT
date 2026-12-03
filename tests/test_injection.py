# tests/test_injection.py
"""prompt_injection lanes: another prompt in the cross-attention of chosen blocks."""

import numpy as np
import pytest

BASE = {"width": 64, "height": 64, "num_inference_steps": 4, "guidance_scale": 5.0, "seed": 9}


def _render(model, prompt, lanes=None, **extra):
    from gradient.ai.diffusion.models import Text2ImageRequest
    from gradient.ai.diffusion.pipelines import generate_images

    req = Text2ImageRequest(model_id=model, prompt=prompt, modulation=lanes, **{**BASE, **extra})
    result = generate_images(req)
    return np.asarray(result.images[0]).astype(np.int16), result.params


def lane(**kw):
    return {"type": "prompt_injection", "prompt": "a blue cat", "targets": "sdxl-style", **kw}


def test_injection_changes_only_while_active(tiny_sdxl):
    plain, _ = _render(tiny_sdxl, "a red dog")
    injected, params = _render(tiny_sdxl, "a red dog", [lane()])
    assert params["prompt_injection_layers"] == {"sdxl-style": 1}
    assert params["prompt_injection_steps"] == {"sdxl-style": 4}
    assert params["modulation_applied"]["prompt_injection"] is True
    assert not np.array_equal(plain, injected)
    # a lane runs on steps floor(start·N) to ceil(end·N) - 1: 0.9-1.0 of 2 steps is the last one
    _, late = _render(tiny_sdxl, "a red dog", [lane(start=0.9, end=1.0)], num_inference_steps=2)
    assert late["prompt_injection_steps"] == {"sdxl-style": 1}
    _, half = _render(tiny_sdxl, "a red dog", [lane(start=0.5, end=1.0)], num_inference_steps=4)
    assert half["prompt_injection_steps"] == {"sdxl-style": 2}
    # blending with weight 0 keeps the main prompt
    zero, _ = _render(tiny_sdxl, "a red dog", [lane(mode="blend", value=0.0)])
    assert np.abs(zero - plain).max() <= 1


def _first_cross_up_block(model) -> str:
    """Read from the model: real SD 1.5's first up block has no attention, the tiny one's has."""
    from gradient.ai.diffusion.loading import get_pipeline

    pipe, _ = get_pipeline(model)
    i = next(i for i, b in enumerate(pipe.unet.up_blocks) if getattr(b, "attentions", None))
    return f"up_blocks.{i}.attentions.{len(pipe.unet.up_blocks[i].attentions) - 1}*"


def test_injecting_the_same_prompt_changes_nothing(tiny_sd):
    plain, _ = _render(tiny_sd, "a red dog")
    block = _first_cross_up_block(tiny_sd)
    same, params = _render(tiny_sd, "a red dog", [lane(prompt="a red dog", targets=block)])
    assert params["prompt_injection_layers"] == {block: 1}
    assert np.abs(same - plain).max() <= 1
    other, _ = _render(
        tiny_sd, "a red dog", [lane(prompt="a long green lizard", targets="up_blocks.*")]
    )
    assert not np.array_equal(other, plain)


def test_injection_errors(tiny_sd, tiny_flux):
    from gradient.ai.diffusion.models import ModulationLane

    with pytest.raises(ValueError, match="need targets"):
        ModulationLane(type="prompt_injection", prompt="x")
    with pytest.raises(ValueError, match="matches no cross-attention"):
        _render(tiny_sd, "a dog", [lane(targets="*attn1")])  # self-attention only
    with pytest.raises(ValueError, match="No attention layers"):
        _render(tiny_sd, "a dog", [lane(targets="down_blocks.99.*")])
    with pytest.raises(ValueError, match="UNet model"):
        _render(tiny_flux, "a dog", [lane()], guidance_scale=1.0)


@pytest.fixture
def style_file():
    from gradient.ai.diffusion import styles

    path = styles.styles_dir() / "blocks.csv"
    path.write_text('name,prompt,negative_prompt\nInk,"ink wash of {prompt}, sepia",photo\n')
    yield
    path.unlink(missing_ok=True)


def test_style_blocks_position(tiny_sdxl, tiny_sd, style_file):
    plain, _ = _render(tiny_sdxl, "a red dog")
    blocks, params = _render(tiny_sdxl, "a red dog", styles=["Ink"], style_position="blocks")
    assert params["style_injection"] == "ink wash of a red dog, sepia"
    assert "styled_prompt" not in params  # the main prompt stays as it is
    assert params["styled_negative_prompt"] == "photo"
    assert params["prompt_injection_layers"] == {"sdxl-style": 1}
    assert not np.array_equal(plain, blocks)
    _, sd = _render(tiny_sd, "a red dog", styles=["Ink"], style_position="blocks")
    assert sd["style_blocks_applied"] is False
    assert sd["styled_prompt"] == "a red dog, ink wash of, sepia"  # placed after the prompt


def _unet(down, up):
    from diffusers import UNet2DConditionModel

    return UNet2DConditionModel(
        block_out_channels=(4,) * len(down),
        layers_per_block=2,
        sample_size=16,
        down_block_types=down,
        up_block_types=up,
        cross_attention_dim=8,
        attention_head_dim=2,
        norm_num_groups=2,
    )


def test_presets_follow_the_unet_structure(tiny_sd, tiny_sdxl):
    from gradient.ai.lab.probes import INJECTION_PRESETS, preset_pattern

    # SDXL's layout: InstantStyle's blocks exactly
    sdxl = _unet(
        ("DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
        ("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"),
    )
    for name, pattern in INJECTION_PRESETS.items():
        assert preset_pattern(sdxl, name) == pattern
    # SD 1.5's layout: the first up block has no attention, the last down block neither
    sd15 = _unet(
        ("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
        ("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3,
    )
    assert preset_pattern(sd15, "sdxl-style") == "up_blocks.1.attentions.1.*attn2"
    assert preset_pattern(sd15, "sdxl-layout") == "down_blocks.2.attentions.1.*attn2"
    assert preset_pattern(sd15, "up_blocks.*") is None  # a pattern, not a preset

    # the tiny models have two levels: the style block sits where SDXL's does, the layout block
    # (the deepest down block with cross-attention, one attention) does not, and the report says so
    for model in (tiny_sd, tiny_sdxl):
        _, style = _render(model, "a red dog", [lane()])
        assert style["prompt_injection_layers"] == {"sdxl-style": 1}
        assert "modulation_notes" not in style
        _, layout = _render(model, "a red dog", [lane(targets="sdxl-layout")])
        assert layout["prompt_injection_layers"] == {"sdxl-layout": 1}
        assert any(
            "SDXL's down_blocks.2.attentions.1" in n and "down_blocks.1.attentions.0" in n
            for n in layout["modulation_notes"]
        )
