# GRADIENT: Generative Research Lab

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![CI](https://github.com/sandner-art/gradient/actions/workflows/python-app.yml/badge.svg)](https://github.com/sandner-art/gradient/actions/workflows/python-app.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24784449.svg)](https://doi.org/10.5281/zenodo.24784449)

**Author:** Daniel Sandner ([ORCID 0000-0002-1041-814X](https://orcid.org/0000-0002-1041-814X))

> GRADIENT: Generative Research & Architectural Diffusion Interactive Exploration Navigation Toolkit

## Abstract

GRADIENT is an open-source (Apache 2.0) desktop application designed as an advanced workbench for generative AI research, experimental art, and in-depth exploration of diffusion models. It provides a unified, highly interactive, and visually-driven environment that moves beyond the capabilities of standard UIs like Automatic1111 or ComfyUI. Key differentiators include interactive latent space navigation, direct modulation of diffusion architecture components, integrated research tooling, and agentic assistance, fostering deeper understanding and novel creative workflows.

## Motivation

While powerful, existing generative AI tools often present fragmented workflows, limited introspection into model internals, and lack intuitive interfaces for non-standard experimental manipulation. GRADIENT aims to provide a cohesive platform focused on:

1.  **Deep Visualization:** Enabling researchers and artists to "see inside" the diffusion process and latent space.
2.  **Interactive Experimentation:** Facilitating novel methods of control and exploration beyond static prompting.
3.  **Reproducible Research:** Integrating tools for systematic evaluation, logging, and analysis.
4.  **Structural Creativity:** Offering capabilities to manipulate the generative process itself for unique artistic outcomes.

## What works today (v0.12.0)

*   **Any diffusers model family:** SD 1.5, SDXL, SD 3.5, FLUX.1, FLUX.2, FLUX.3 Image [klein], Qwen-Image, Z-Image, Chroma, Sana, Krea 2 and more (diffusers folders, modular checkpoints, Hub repos, and SD/SDXL/SD3/FLUX single-file checkpoints).
*   **Built-in Model Manager:** a verified catalog of base models, LoRAs, VAEs, ControlNets and GGUF LLMs; one-click downloads from Hugging Face, any repo/file link, or direct URLs (e.g. Civitai), with progress, cancel and resume. Also on the command line.
*   **Text-to-image, image-to-image, XYZ grids** with presets, LoRAs, embeddings, scheduler choice, **custom sigma schedules** and **scheduled CFG** (`linear(9,3)`, keyframes `9@0,4@20`).
*   **Prompts as in A1111:** prompts longer than 75 tokens continue in further chunks instead of being cut off; `(word:1.2)`, `BREAK`, prompt editing `[cat:dog:0.5]` and alternation `[cat|dog]` work on SD 1.x/2.x and SDXL. A live **tokens view** shows the chunks and weights as you type. **Styles** from an A1111 `styles.csv` (before, after, in a template, in their own chunk, or from a later step), and an **embeddings** picker next to the LoRAs.
*   **Relighting:** up to four coloured suns and lamps over the PBR maps light textures and ordinary pictures, seamless when the texture is; *Explore it* lets the model make the new light natural, with the height map as depth. A built-in experiment measures it. **Marigold** normals and materials as a map method. **GRADIENT as a Unity backend**: [docs/unity.md](docs/unity.md).
*   **Regional prompts:** up to eight boxes with their own prompts (SD 1.x/2.x, SDXL). **★ Recommended sizes** per model family.
*   **Seamless textures and PBR maps:** *Tiling* renders images that repeat left–right, top–bottom or both (SD 1.x/2.x and SDXL exactly; SD 3.5 and FLUX.1 by latent rolling), checked in the **Tile** view with a seam score. The **Maps** view makes normal, height, AO, albedo, curvature, roughness, metallic and Unity/HDRP/glTF packed maps from any image with the Texture Map Generator's networks ([sandner-art/pbr-experiments](https://github.com/sandner-art/pbr-experiments), downloaded from the Maps view), seamless when the texture is.
*   **Everyday renderer:** queue as many images as you like (batch count, one job per prompt line), keep working while they render, and reorder, cancel or retry jobs in the **Queue** panel. **LoRAs stay loaded**, so changing their weights or switching back to one you used costs nothing. Works the same for SD 1.5 and the newest models.
*   **Live preview beside the form:** watch a render develop step by step (a denoised estimate, cheap enough for every step), then see the result large; compare two results with a wipe slider, or see a whole batch. **Send to Lab** takes the form's settings into the Lab.
*   **Works like a desktop app:** right-click images, queue jobs and the viewer for their actions (use settings, use as input, send to Lab, rate, favourite, copy, export, delete), and the mouse's back button (or Alt+Left) goes back inside GRADIENT: it closes the viewer or the queue, and returns to the previous tab or gallery view.
*   **Experiments:** a question and the runs made to answer it. While one is active, every job joins it (renders, grids, Lab tools); its log keeps each job's timings, model and quantization and the request to queue it again; notes, files, export and import as a zip, *Queue again* on another machine.
*   **Scripted experiments and profiles:** Python scripts that drive GRADIENT over its API inside an experiment, started from the Experiments panel with a form. Built in: a **model profile** (stable CFG range, enough steps, how early it settles, variety, prompt adherence, on control prompts), a **LoRA, embedding or style profile** (working range, where it acts, leakage, trigger dependence, variety, the best style placement), the **linked small renders** test and the **prompt upsampler** test (FLUX.3's upsampler vs the request as written). Each writes a report, tables and sheets of maps, and records what it ran on (GPU, RAM, versions, model hashes). Run them on **Kaggle or Colab** with `notebooks/GRADIENT_cloud.ipynb` and import the results next to your local runs.
*   **Settings from any image:** drop a PNG, JPEG or WEBP anywhere on GRADIENT to read its settings (GRADIENT, A1111/Forge, ComfyUI, InvokeAI) and use them, open the Lab tool that made it, or use it as the input image. Every Lab image carries its settings and what the map means, with descriptive file names.
*   **Gallery:** every image GRADIENT makes (renders, grid cells, Lab results), with search, filters by model, type, rating and tag, favourites, star ratings, notes, bulk edits, a full-screen viewer with keyboard shortcuts, and a per-run view. *Use settings* sends an image's exact settings (LoRAs included) back to the form.
*   **Project folders for other tools:** export a selection or a filtered view into a folder with XMP sidecars (tags, rating, prompt) that [Kurator](https://github.com/eigensoundlab/kurator), digiKam, Lightroom and darktable read, and that [ArtAgents](https://github.com/sandner-art/ArtAgents) can caption. **Sync** brings their tags, ratings and captions back into the gallery, each marked with where it came from.
*   **A backend for other apps:** apps queue renders over the API with a `group`, `tags` and `origin`, so a sweep (e.g. an [ArtAgents](https://github.com/sandner-art/ArtAgents) LoRA test) lands in one gallery run, tagged, and a LoRA that doesn't fit the model is reported back. An optional API token protects GRADIENT when other computers use it.
*   **Reproducibility:** every image is generated with its own seeded generator, saved with full parameters in PNG metadata and logged to a local SQLite experiment database. PNGs also carry an A1111-style `parameters` text, so other tools (image managers, taggers, other UIs) can read the prompt, seed and LoRAs.
*   **Fix and extend any picture (Explorer):** explore a photo or any image, not only renders, with every pixel outside the region kept. **Zoom in** on a small detail, redraw it at the model's full resolution and **paste it back**; **Find** (OWLv2, Grounding DINO) and **Auto fix** faces, eyes, hands or text, ranked by new detail, look kept and seam; **pan, zoom out and turn** the view with the picture continued; **refocus** by depth (Depth Anything 3); **Drawn by** inpainting and edit models (FLUX.1 Fill, SD/SDXL inpainting, FLUX.1 Kontext, Qwen-Image-Edit); tile seam repair; ✨ **Describe** writes prompts with a vision model.
*   **Explorer: travel through the model, region by region.** Mark a region on any image and see *when* it settles during denoising (measured with branches, next to a free estimate from the render itself), *which words* act on it (with alternatives from the text encoder's vocabulary or the local LLM), then **branch** it from any step: new noise, other words, a prompt mix or LoRA weights, while the rest of the image stays exactly as it was. Continue from any branch to go further; the path is saved with every image, so right-click → *Explore…* picks it up later. In the Lab and as **Explore** beside the render forms; works with SD 1.5/SDXL, SD 3.5, FLUX.1/2 and FLUX.3 (GGUFs too).
*   **Lab tab** for looking inside a generation:
    *   **Maps:** formation (when each place stops changing), **sensitivity sweeps** of CFG, steps, a LoRA's or a word's weight (how much changes per unit, where, and where the composition jumps), **seed variance and uncertainty** (what the prompt fixes and what is left to chance) and the **guidance map** (where and when the prompt pushes).
    *   **Taylor preview:** one exact derivative of the image with respect to CFG (forward-mode autodiff through the whole sampler on SD 1.x/SDXL, finite differences elsewhere). A slider then previews nearby CFG values instantly, and you can check the prediction against a real render.
    *   **Structural modulation lanes:** switch or blend the prompt, change guidance, scale chosen attention layers or a LoRA weight for part of the denoising run. Lanes also work in every API generation request.
    *   **Attention maps:** where each word or concept is in the image. **ConceptAttention** on FLUX.1, FLUX.2 and SD 3.5 locates any concept word (it doesn't have to be in the prompt) and shows a segmentation. Per-word cross-attention covers SD 1.x/SDXL. Both only read activations, so the image doesn't change.
    *   **Token ablation:** leave one word out, re-render with the same seed and measure the change in DINOv3 (or DINOv2) feature space. This causal influence measure works for every model family.
    *   **Style check:** styles × positions × seeds in one run, each image scored for style strength and for how much of the subject survives, on a scatter plot. A **prompt injection** lane sends a style only into the blocks that carry style (SDXL).
*   **Linked noise:** a small render can start from the coarse part of the noise of the render 2–16× bigger with the same seed, to test whether small renders preview seeds.
*   **Quantized models**: load any model in 8-bit or 4-bit (bitsandbytes), int8/fp8 (torchao) or from a GGUF denoiser file, chosen per render (**Precision** next to the model), so full precision and quantized can be compared side by side, also as an XYZ grid axis. LoRAs work on top. The Lab's **Quantization check** measures what it costs and changes: memory, speed, image differences (PSNR, SSIM, DINO features relative to a seed change) and whether Lab analyses still agree.
*   **Memory modes** for small GPUs: full GPU, model offload, group offload with CUDA streams, sequential offload, picked automatically from model size and free VRAM. The **Memory** button shows what is loaded and frees VRAM in one click, the Lab's metric models included.
*   **Local LLM chat** (GGUF via llama.cpp) for prompt work.

Further research features (output atlas, attribute directions, agentic art director) are reviewed against the current state of the art in [docs/research/research_review_2026-10.md](docs/research/research_review_2026-10.md).

## Installation

Requirements: **Python 3.11–3.13**, **Node.js ≥ 22.17** (to build the web UI), git. An NVIDIA GPU is recommended; Apple Silicon and CPU also work (slowly for large models).

```bash
git clone https://github.com/sandner-art/gradient.git
cd gradient
./install.sh                # Linux / macOS
```

On Windows (PowerShell):

```powershell
git clone https://github.com/sandner-art/gradient.git
cd gradient
powershell -ExecutionPolicy Bypass -File install.ps1
```

The installer:

1. installs [uv](https://docs.astral.sh/uv/) if needed and creates `.venv` (Python 3.12),
2. detects your hardware and installs the matching PyTorch build,
3. installs GRADIENT (`pip install -e .`),
4. builds the web UI (if Node.js is available).

Options: `--cpu`, `--legacy-gpu`, `--with-llm` (adds llama-cpp-python, compiled locally), `--with-quant` (quantization backends: bitsandbytes, torchao, gguf), `--dev`, `--no-frontend` (PowerShell: `-Cpu`, `-LegacyGpu`, `-WithLlm`, `-WithQuant`, `-Dev`, `-NoFrontend`).

### Updating

```bash
./update.sh                 # newest release
./update.sh --main          # latest development version (main branch)
./update.sh --check         # only show whether an update is available
```

On Windows: `powershell -ExecutionPolicy Bypass -File update.ps1` (options `-Main`, `-Check`).

Without `--main` (PowerShell `-Main`) the script switches to the newest release tag, so `git status` then says *HEAD detached at v0.x*: that is expected. To try features that are not released yet (they are listed under *Unreleased* in the changelog), use `--main`; a plain `./update.sh` later goes back to the newest release. If you develop in this checkout, always use `--main`.

The update script fetches the new version with git, then re-runs the installer, so dependencies and the web UI are rebuilt too. Installer options pass through (`./update.sh --legacy-gpu`; PowerShell `-LegacyGpu`). Models, outputs, the experiment database and `config/config.yaml` are not tracked by git, so updates keep them. If you edited files that are tracked, the script lists them and stops, so nothing is overwritten.

### PyTorch and your GPU

| Hardware | What the installer does |
|---|---|
| NVIDIA RTX 20xx and newer, driver R580+ (CUDA 13) | PyTorch 2.15 + CUDA 13.2 |
| NVIDIA with an older driver (CUDA 12.x) | PyTorch 2.14 + CUDA 12.6 (update the driver to get 2.15) |
| NVIDIA GTX 9xx/10xx, Titan V (Maxwell/Pascal/Volta) | PyTorch 2.14 + CUDA 12.6, the last build that supports them (`--legacy-gpu`) |
| Apple Silicon | PyPI build with MPS |
| AMD (ROCm) | pick a wheel index at [pytorch.org](https://pytorch.org/get-started/locally/) and run `TORCH_INDEX_URL=<url> ./install.sh` |
| No GPU | CPU build |

Manual install (any platform): install PyTorch for your hardware from [pytorch.org](https://pytorch.org/get-started/locally/), then `pip install -e ".[dev]"` and `cd frontend && npm ci && npm run build`.

## Quick start

```bash
./run.sh                    # Windows PowerShell: .\run.bat   (cmd.exe: run.bat)
```

The first start can take a minute while PyTorch loads; the browser opens when the server is ready. Otherwise open **http://127.0.0.1:8000**. With no models installed, GRADIENT opens the **Models** tab: pick something from the catalog (good first choices: *SDXL-Turbo* for 8 GB GPUs, *FLUX.2 [klein] 4B* or *Z-Image-Turbo* for 16 GB+) and press **Download**. When it finishes, select it in *Text-to-Image* and click **Use these** to apply the model's recommended size, steps and guidance.

Press **Queue** (or Ctrl+Enter in the prompt) and keep going: renders run one after another, the **Queue** button in the header shows progress, and finished images appear under the form and in the **Gallery**. In the gallery, click an image for the viewer (←/→ to browse, 1–5 to rate, F to favourite, Delete twice to delete). The [user guide](docs/user_guide.md) has more.

API docs live at http://127.0.0.1:8000/docs.

## Models

### Downloading

*   **In the UI:** *Models* tab → catalog → *Download*. Or paste a Hugging Face repo (`stabilityai/sdxl-turbo`), a huggingface.co file link, or a direct https link into *Add from Hugging Face or URL*.
*   **On the command line:**

    ```bash
    .venv/bin/gradient models catalog                    # list the curated catalog
    .venv/bin/gradient models download sdxl-turbo        # by catalog id
    .venv/bin/gradient models download stabilityai/sdxl-turbo
    .venv/bin/gradient models download unsloth/Qwen3.5-4B-GGUF --type llm     # picks the Q4_K_M file
    .venv/bin/gradient models download "https://civitai.com/models/123?modelVersionId=456" --type lora
    .venv/bin/gradient models list
    .venv/bin/gradient models delete diffusers sdxl-turbo
    ```

On Windows use `.venv\Scripts\gradient.exe` instead of `.venv/bin/gradient`.

Downloads resume after a cancel or a dropped connection. Files are staged in a hidden `.staging` folder and only appear in model lists once complete.

**Gated models** (FLUX.1 [schnell]/[dev], SD 3.5, FLUX.2 [dev]/[klein 9B], Krea 2): accept the licence on the model's Hugging Face page, create a read token at https://huggingface.co/settings/tokens, then either `export HF_TOKEN=hf_...` before starting GRADIENT, run `.venv/bin/hf auth login`, or paste the token into the Models tab for the session. For Civitai links that need an account, set `CIVITAI_TOKEN`.

The catalog lives in [`config/model_catalog.yaml`](config/model_catalog.yaml); add your own entries with the same fields.

### Folder layout (bring your own models)

```
data/models/
  diffusers/     diffusers-format folders (model_index.json)
  checkpoints/   single-file .safetensors checkpoints (SD1.x, SDXL, SD3, FLUX, ...)
  lora/          LoRA files or PEFT folders
  vae/           VAE files or folders
  controlnet/    ControlNet folders
  embeddings/    textual inversion files
  llm/           GGUF chat models
```

**Models on other drives, ComfyUI or A1111 folders:** Models tab → *Model folders* → add any folder; GRADIENT detects its layout (its own, a ComfyUI `models` folder, or an A1111/Forge `models` folder, sub-folders included) and searches all of them. Pick which GRADIENT-layout folder downloads go to. The same in `config/config.yaml` under `paths.models.search_dirs` (a path, or `{path, layout}`) and `paths.models.download_dir`, or with `GRADIENT_MODEL_DIR`. GRADIENT never deletes files in another app's folder.

## Configuration

Defaults are in [`config/default_settings.yaml`](config/default_settings.yaml); put overrides in `config/config.yaml` (start from [`config/config.example.yaml`](config/config.example.yaml)) or environment variables (see [`.env.example`](.env.example)). Most useful:

| Setting | Env var | Purpose |
|---|---|---|
| `performance.memory_mode` | `GRADIENT_MEMORY_MODE` | `auto` (default), `gpu`, `balanced`, `low`, `minimal` |
| `performance.max_cached_pipelines` | | how many models stay loaded (default 1) |
| `performance.free_memory_before_experiments` | | free models an experiment script doesn't use before it starts (default true) |
| `performance.attention_backend` | | e.g. `flash`, `sage` (default: PyTorch SDPA) |
| `paths.models.search_dirs` | `GRADIENT_MODEL_DIR` | model folders (paths or `{path, layout}`) |
| `paths.models.download_dir` | | where downloads go (default: the first GRADIENT-layout folder) |
| `downloads.hf_token` | `HF_TOKEN` | Hugging Face token for gated models (or *Save token* in the Models tab) |
| `app.port` | `GRADIENT_APP_PORT` | server port |

## Development

```bash
./install.sh --dev
make run            # or: make dev  (API with auto-reload)
make frontend-dev   # Vite dev server on :5173, proxies /api to :8000
make check          # ruff, pytest, svelte-check, vitest
```

Backend tests run offline on CPU: they build a tiny random-weight Stable Diffusion pipeline and a fake Hugging Face Hub, so generation and downloads are tested end to end without network or GPU.

Stack: Python 3.11+, FastAPI, diffusers 0.42, transformers 5, PyTorch 2.15, SQLAlchemy 2.1 · SvelteKit 3, Svelte 5, Vite 8, Tailwind CSS 4, Storybook 10, Vitest 5.

## Core Concepts

*   **Latent Space Navigation:** Instead of relying solely on text prompts, GRADIENT allows direct visual exploration and interaction within the high-dimensional latent space where images are formed.
*   **Structural Modulation:** GRADIENT exposes controls to modify aspects of the diffusion model's *architecture* or *sampling dynamics* during generation, enabling unique artistic effects unachievable through standard parameter tuning.
*   **Experiment-Centric Workflow:** Research tasks are first-class citizens, with integrated tools for batching, systematic parameter sweeps, and automated logging for reproducibility.

## Architecture Overview

A FastAPI backend runs all model work (diffusers, llama.cpp) in a worker thread behind a GPU lock, so the API stays responsive during generation and downloads. The SvelteKit UI is built as a static single-page app and served by the same process. See [docs/architecture.md](docs/architecture.md).

## Roadmap

See the prioritized milestones in [docs/research/research_review_2026-10.md](docs/research/research_review_2026-10.md#9-roadmap-next-three-milestones): an instrumented, architecture-agnostic sampler with live x₀ previews and a job queue; measurement tools (JVP sensitivity, an output-space atlas, metrics); then steering and interpretability (σ-timeline modulation, ConceptAttention, attribute directions) and an experiment-designing agent.

## Contributing

Contributions are welcome. Use GitHub Issues for bug reports and feature requests. Please run `make check` before opening a pull request.

## License

This project is licensed under the Apache License, Version 2.0. See the `LICENSE` file for details. Models downloaded through GRADIENT keep their own licences (shown in the catalog); several are non-commercial.

## Citation

GRADIENT is archived on Zenodo. The DOI [10.5281/zenodo.24784449](https://doi.org/10.5281/zenodo.24784449) cites all versions and resolves to the latest; each release also has its own DOI, listed on that page (cite it for the exact version you used). `CITATION.cff` holds the citation metadata, which GitHub shows as *Cite this repository* (APA and BibTeX).

```bibtex
@software{Sandner_GRADIENT,
  author = {Sandner, Daniel},
  title = {{GRADIENT: Generative Research \& Architectural Diffusion Interactive Exploration Navigation Toolkit}},
  year = {2026},
  version = {0.12.0},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.24784449},
  url = {https://doi.org/10.5281/zenodo.24784449}
}
```
