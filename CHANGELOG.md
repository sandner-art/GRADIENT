# Changelog

## Unreleased

### FLUX.3 in the Explorer
- **FLUX.3 Image [klein]** (distilled and base, full precision, quantized or GGUF) works in the Explorer: branches, explored pictures, Zoom in and Auto fix, pans and zoom outs, Turn, Refocus and the settle map. FLUX.3 reads an input image as a reference, so its branches noise the estimate themselves with each branch's seed (drawn as FLUX.3 draws its own starting noise) and run the parent's remaining schedule exactly (a branch at step 0 with the render's seed reproduces the render); pictures are encoded with its VAE and noised to each level. Word suggestions use ablation; mixing in a prompt says it isn't supported yet.

### FLUX.2 [klein] in the Explorer
- The Explorer failed on FLUX.2 [klein] (*'Flux2KleinPipeline' object has no attribute '_unpack_latents'*): its latents are packed tokens it only unpacks with position ids, and its image input is a reference. It now works as FLUX.3 does: branches, pictures, zoom, refocus and the settle map. FLUX.2 renders also get the **live preview** and seamless **latent rolling** (both skipped it).

### Exploring an image
- **The image's settings go to the Lab**: exploring an image (*Explore…*, a dropped file, a relit PBR set) fills the Lab's settings with the image's own (prompt, negative prompt, size, steps, CFG, seed, sampler), so the Lab shows and uses what the Explorer uses. Another app's image (A1111/Forge, ComfyUI, InvokeAI) keeps its prompt and settings with the Lab's model; its prompt was dropped before.

### Prompt upsampling
- **✨ Upsample** beside Text-to-Image's prompt: FLUX.3's prompt upsampler (black-forest-labs/flux-3-image-klein-pup, a Qwen3.5-9B fine-tune, in the catalog) rewrites a short request in detail, with its own system prompts (text-to-image mode); *↶ Short prompt* undoes it. Local with transformers (bf16, fp16 without bf16, 8-bit when it doesn't fit, spread over the GPUs), or in Ollama / an OpenAI-compatible server; any model can be given its system prompt. `POST /prompts/upsample`, `GET /prompts/upsamplers`, settings `upsample.*`.
- **Prompt upsampler experiment** (built in): requests as written vs upsampled (and other models given the same system prompt), same seeds; adherence to the request (CLIP/SigLIP), variety (spatial DINO), quoted text kept, time; paired gains with 95% intervals. A preset in the Kaggle notebook (FLUX.3 [klein], the upsampler and Qwen3.5-4B; one GRADIENT seeing both T4s), with a smoke test that flags black or flat images (fp16 overflow).

### Experiments
- **Run info**: every script run records the date and time, the machine (GPU and VRAM, RAM, CPU, OS, Kaggle/Colab, an anonymous machine id), the package versions and performance settings, the script's version, and the models, LoRAs and embeddings it names with their identifiers (Hub repo and revision, sha256 and AutoV2 of files, a folder fingerprint); at the end its time, renders, seconds per render and peak VRAM and RAM. In the experiment's log and a run-info file under Files (exported with it), in *Script runs*, and for scripts as `ctx.run_info()`. `GET /scripts/runs/{id}/info`.
- **Linked small renders, version 2**: spatial DINO (features compared cell by cell) instead of one DINO vector per image, which can't tell seeds of one prompt apart; top-k and mean reciprocal rank besides top-1, each with chance and a 95% interval; a combined measure; per-prompt results; render times; 8 prompts × 8 seeds by default, the control at the first factor only.
- **Kaggle and Colab**: `notebooks/GRADIENT_cloud.ipynb` installs GRADIENT, starts it headless (one per GPU: Kaggle's two T4s run two experiments at once), downloads models, runs experiment scripts and exports the experiments as zips to import at home. `gradient.cloud` (standard library only) does the steps.
- `POST /lab/embed` takes `spatial` (DINO): the patch features pooled to a grid, one vector per cell.
- **Memory between runs**: starting a script frees what earlier work left loaded and the script doesn't name (other image models, vision/depth/PBR models, LLMs, Explorer caches), in VRAM and in RAM (offloaded weights). Unloading also hands freed RAM back to the system on Linux. `performance.free_memory_before_experiments`.

### Moving models
- **Move…** on an installed model moves it to another GRADIENT model folder (another drive): a rename on one drive, else a copy with progress, then the original is deleted; cancellable; its manifest entry moves along. `POST /models/move`.
- The catalog card of a model downloaded **For GGUF** keeps **Download full** (it showed *Installed*, so the full model couldn't be downloaded).

### Model folders
- **Several model folders, on any drive, in other apps' layouts**: Models tab → *Model folders* adds a folder; its layout is detected: GRADIENT's own, a **ComfyUI** `models` folder (checkpoints, diffusion_models, unet, loras, vae, controlnet, embeddings) or an **A1111 / Forge** `models` folder (Stable-diffusion, Lora, LyCORIS, VAE, ControlNet, and `embeddings` next to it). Their sub-folders are searched too (models named like `flux/x.gguf`). All folders are searched in order; **downloads go** to the GRADIENT-layout folder you pick. GRADIENT doesn't delete files in another app's folder. Also in the settings: `paths.models.search_dirs` entries can be `{path, layout}`, and `paths.models.download_dir`. Each GRADIENT folder keeps its own `manifest.json`; they are read together.
- `GET /models/locations`, `PUT /models/locations`.

### Hugging Face token
- The Models tab always has the token field (it was hidden once any token was found, so a wrong one couldn't be replaced there). It shows **whose token** is used and where it comes from (`downloads.hf_token`, `HF_TOKEN`, `hf auth login`), **Check access** tests a gated repo with it before downloading (and says when a fine-grained token lacks access to gated repos), and **Save token** stores it as `hf auth login` does. A gated download that fails with a token says the account has no access, instead of asking for a token.
- With **several accounts**: a gated download that fails names the account of the token used, so you know which account has to accept the licence.
- `GET /models/hf-token`, `POST /models/hf-token`, `POST /models/hf-token/check`.

### GGUF files
- A model downloaded **For GGUF** says so under Precision while no GGUF for it is there (it rendered nothing and the error pointed to an empty list). **Get a GGUF…** under Precision lists the GGUF files the catalog knows for it (FLUX.3 Image [klein] and base: unsloth's conversions, about 3.3 GB at Q3 to 6.1 GB at Q8_0) with their sizes and downloads one; the list re-reads when you open Precision again.
- GGUFs (and other single files) in **sub-folders** of a GRADIENT checkpoints folder are found (`flux3/x.gguf`), and can be deleted from the Models tab.
- **FLUX.3 GGUFs rendered nothing** (*expected m1 and m2 to have the same dtype, but got: unsigned char != c10::BFloat16*): with every weight matrix quantized, as in the published files, the transformer reported `uint8` as its dtype (diffusers skips the norms it keeps in fp32 when it looks for one) and the modular FLUX.3 blocks cast the latents to it. A GGUF denoiser now reports its compute dtype. The tests' GGUF is laid out like the published ones.
- Catalog entries can name `gguf_repos`; `GET /system/quantization` returns `needs_gguf` and `gguf_repos`; `GET /models/hf-files?repo_id=` lists a repo's files of a type with sizes.

### Guidance on guider pipelines
- The **guidance map** works on FLUX.3 base (and FLUX.2 [klein] base, Chroma, Qwen-Image and FLUX.1 with true CFG): their guider makes the conditional and the unconditional prediction as two calls, which the map didn't pair, so it stopped with *made no unconditional prediction*. Predictions are now paired by their latents and timestep, as in one batched call (SD 1.x, SDXL, SD 3.x) or two calls in a row; a batch of different images is never taken for a pair.
- **Spatial guidance** (Explorer: guidance inside / outside the region) works on those models too, packed latent tokens included: the unconditional call is rescaled so the guider's own formula gives the region's scale. Where a model has no CFG to vary (guidance-distilled), the branches say that spatial guidance did nothing; it changed nothing silently before.

### Step counting, layers and citation
- **Probes, progress and scheduled guidance count the pipeline's real calls**, read from its sampler's timesteps: PNDM (SD 1.5's default) runs steps + 1, Heun and KDPM2 2 × steps − 1, and image-to-image the tail its strength leaves. They assumed one call per step of the full schedule: a guidance schedule reached its end one call early on PNDM and halfway through on Heun, on image-to-image only its first part ran, and probes saw more steps than they were told of.
- The **`sdxl-style` and `sdxl-layout` injection presets** find their blocks by the UNet's structure (the first up block with cross-attention, the deepest down block with it). SDXL is unchanged; in SD 1.5, whose first up block has no attention, `sdxl-style` now targets `up_blocks.1.attentions.1` (it matched no layer), and the run's notes name the block used.
- Tests read latent sizes, channel counts and block layout from the loaded model; the seamless-tiling test shifts by whole multiples of the UNet's downsampling (8 latent pixels in SD 1.5).
- **Citation**: the Zenodo DOI for all versions, [10.5281/zenodo.24784449](https://doi.org/10.5281/zenodo.24784449), and the author's ORCID are in `CITATION.cff` and the README (badge and BibTeX).

### Install
- The installers add **torchvision** matching the installed torch (transformers' fast image processors; it is skipped when the index has none for that torch).
- A **torchao** that doesn't work with the installed torch is reported in Precision (with the fix) instead of failing when a model loads.

## 0.12.0 (2026-12-02)

The Explorer fixes and extends pictures: any picture, zoom in and paste back, Find and Auto fix, pan, zoom out and turn, refocus, inpainting and edit models. Relighting and PBR maps × diffusion, Marigold, regional prompts, tile seam repair, sessions kept, Describe.

### Relighting
- The PBR Maps view's lit preview **relights**: up to four lights, each a sun (a direction) or a lamp (a point, falling off with distance), with colour, intensity and height, dragged on the preview; ambient colour and level; presets (warm key with cool rim, three-point, top light, red and blue gels). It works on ordinary pictures as well as textures (*Picture* lights the image itself). **Keep tileable** (seamless sets, on by default): lamps repeat across the seamless edges (a periodic, smooth distance), so a relit texture still tiles.
- **Maps (advanced)**: normal depth, AO strength, specular highlights (Blinn-Phong with the roughness and metallic maps, or a roughness where there is no map), metallic and exposure. The defaults reproduce the lit preview exactly.
- **Use as input (image-to-image)** renders the relit image at full size into Image-to-Image (strength 0.35, the source image's settings), so the model makes the new light look natural; **Save PNG** keeps the lights in the file's settings.

### Explorer: lock to any image
- **Explore a picture**: any image, rendered here or not (a photo, a drawing, an image-to-image render), in the Lab (*Explore a picture…*), by dropping it on the app (*Explore this picture*), or from the gallery (*Explore…* on an image whose run can't be replayed). The Explorer makes the picture's path through the model (encoded, then noised to each step's level with one fixed noise), so branches work as for a render and every pixel outside the region stays exactly the picture's. The prompt for the new parts is editable beside the picture.
- **Keep the region's structure**: branches keep the region's coarse shapes (blocks of about 128 to 16 pixels) and get new detail only. For fixing details, deblurring, and variations that keep the composition.
- **Presets** *Fix detail* and *Deblur* (structure kept and the step to branch from); each branch shows its fine detail compared with the image (*detail ×1.4*).

### Zoom in: detail fixer and tiled upscaler
- **Zoom into the region**: the region with a margin, upscaled to the model's size (up to ×4), explored as a picture. Branch it, compare, then **Paste back** the best branch: downscaled, its broad colour shift removed, only the region changed (feathered inside it). Saved to the gallery; zooms nest; *Back without pasting* returns.
- **Upscale by tiles** (×2–×4): enlarges the image, then redraws it tile by tile at the model's size with each tile's structure kept and the overlap its neighbours drew locked. Saved to the gallery.

### Pan and zoom out
- **Pan** (← ↑ ↓ →, by 1/8, 1/4 or 1/2) and **Zoom out** (×1.25, ×1.5, ×2) in the Explorer: the new view keeps the kept part exactly and marks the new part plus a 16 px seam ring to generate from step 0. Pans build a **panorama** (*Save the panorama*).
- Every branch with a region reports its **seam** score (edges on the border against edges beside it; about 1 = invisible).

### Refocus and spatial guidance
- **Refocus** on the marked region: depth from **Depth Anything 3** (Small, Base, Mono Large; the official network code vendored, Apache-2.0) or **Depth Anything V2 Small**, new in the Models tab → Vision, or, without it, the region as the near plane; a lens blur by depth layers (far to near, premultiplied, no dark halos). The result becomes the explored picture, with **newly in focus** (soft before: deblur) and **revealed background** (behind blurred foreground edges) ready to mark and redraw.
- **Guidance in the region / outside** for branches (spatial CFG; SD 1.x, SDXL, SD 3.x): emphasis without blur.

### Samplers
- **LCM and TCD** for every SD 1.x / 2.x / SDXL model (LCM-LoRA, TCD, Hyper-SD, DMD2 need them; diffusers doesn't list them as compatible, so they were refused).
- **Sampler options** as model cards ask: `EulerDiscreteScheduler(timestep_spacing=trailing)` (SDXL-Lightning), the Euler a and DDIM trailing variants (Turbo, Hyper-SD), and `DPMSolverMultistepScheduler(use_karras_sigmas=true)` (A1111's DPM++ 2M Karras; dropped A1111 and ComfyUI settings with Karras now load it). An option never sticks to the next render.

### Explorer
- **Pan and zoom out** no longer draw a new picture around the kept one: the new part is pre-filled with a smooth continuation of the kept part, and **Start** (*anchored* by default: from 25 %, broad layout kept; *close*; *free*) sets where branches begin.
- **A prompt for the new part** of a pan or zoom out, out of the box: the surroundings (with *duplicate, second person, extra head…* added to the negative prompt), or a vision model's description of what surrounds the subject (Describe's new *scene* style), or the picture's own.
- **Save** every image the Explorer shows: the current image and each branch in the viewer too.

### Auto fix: region suggestions and ranked candidates
- **Find** (Explorer → *4 · Zoom in*): an open-vocabulary detector finds faces, eyes, hands, text or anything you name (*a cat, a logo*); found regions are listed with their score, a click marks one. Detectors: **OWLv2 Base** and **Grounding DINO Tiny** (Apache-2.0), new in Models → Vision; setting `lab.detector_model`.
- **Auto fix**: each found (or the marked) region is zoomed in, 2–8 candidates are branched with the structure kept, and the best is pasted back: ranked by new detail, how much of the look is kept, and the seam. The result is explored as the picture; the report says which candidate won and why.
- Branches with a region show **★ best**: the one Auto fix would choose.

### Redraw with inpainting and edit models
- **Drawn by** (Explorer → *3 · Branch*): another model draws the marked region instead of the Explorer's path. **Inpainting models** (FLUX.1 Fill [dev], SD 1.5 and SDXL inpainting, new in the catalog) for pans, zoom outs and fixes; **any model's own inpaint pipeline** (derived, sharing its weights: SD 1.x, SDXL, SD 3.x, FLUX.1, FLUX.2 [klein], Qwen-Image, Z-Image, Chroma); **edit models** (FLUX.1 Kontext [dev] and Qwen-Image-Edit-2511, new in the catalog; FLUX.2) take an instruction and redraw only the region (Kontext inpainting) or the whole picture with the region kept. Candidates come back as branches: seam, detail, ★ best, Paste back; *Continue from here* opens one as the picture (zooms and the panorama stay). Options: how much is new (all … subtle), steps, the size it draws at.
- **Auto fix** uses the *Drawn by* model too (strength 0.6: the look kept).
- An inpainting model in Text-to-Image says where it works instead of failing inside diffusers.

### PBR maps × diffusion
- **Explore it** (Maps view, under the lit preview): the relit image opens in the Explorer with the set's **height map as its depth**. Branch the whole image with *Keep the region's structure* so the model makes the new light natural while the light and the forms stay; **Refocus** and **Turn** use the height (near = high) instead of a depth model.
- **Turn** (Explorer → *5 · Pan, zoom out, turn*): ↶ ↷ ⤒ ⤓ by 2°, 4° or 8°: the view rotates around the focal plane by depth (a depth model, or the height map); near things move against far ones, the nearest wins, and what was hidden is pre-filled and marked to draw (branches or *Drawn by* an inpainting model). The depth moves with the view, so turns add up.
- **PBR maps × diffusion** (a built-in experiment): renders a picture (or takes a gallery image), makes its maps, relights it with light presets, then makes each relit image natural by image-to-image at several strengths and by the Explorer with the structure kept, and measures how much of the new light survives, how much structure stays, the new detail and the change; it also refocuses by the height map and turns the view, the uncovered part redrawn. Report, table, summary and a sheet per preset.
- Relighting on the server: `POST /pbr/relight` (a set, its albedo or the picture, a preset or any lights; lamps wrap across the set's seamless edges) and `GET /pbr/relight/presets`, the same lighting as the lit preview.
- Image-to-image whose strength runs no step (strength × steps below 1) says so instead of failing in the pipeline.

### Regional prompts
- **Regions** under the prompt: up to eight boxes with their own prompts and weights, drawn on a frame. Each region's prompt rules its (feathered) box at every step, the main prompt the rest; one picture, not a collage. SD 1.x/2.x and SDXL (pooled prompts per region); other models report `regions_applied: false`. Request field `regions` (`prompt`, `box` as fractions, `weight`, `feather`).

### Seams, profiles, Marigold, Unity
- **Tile seam repair**: the Tile view's *Repair the seams* opens a texture in the Explorer shifted by half with the seams marked; redraw them, then *Shift back ½*. `POST /lab/fix/roll` (with the seam scores).
- **Compare profiles…**: model, LoRA, embedding and style profile cards side by side (`GET /experiments/profiles`).
- **Marigold** as a map method: Marigold Normals v1.1 and IID Appearance v1.1 (albedo, roughness, metallic), new in the catalog (Models → Vision); `method: "marigold"`, listed in `GET /pbr/models` (`marigold`).
- **GRADIENT as a Unity backend**: [docs/unity.md](docs/unity.md) and a sample editor script, `integrations/unity/GradientBackend.cs` (render a seamless texture and its maps on GRADIENT, or maps for selected textures, saved under the Texture Map Generator's names).

### Sizes
- **512×768** among the size presets, and **★ Recommended for …**: the sizes the model's family was trained for, shown in green beside the presets (a note when the current size isn't one of them). The list is `config/resolutions.yaml`, easy to extend: families, aliases (`like`), and name patterns for checkpoints with no family.

### Maps
- **Lights wrap** for every set (as the texture, left ↔ right, top ↔ bottom, both, off): lamps near one edge light the opposite one, so the relit image tiles.

### Session
- **Your session is kept** across reloads and restarts: tabs and sub-tabs, both render forms, the Lab, the Explorer's place (with *Resume*), the preview panel's view, the Maps pane and tool, the XYZ grid, the LLM chat. Saved in `data/ui_state.json` (`GET`/`PUT`/`DELETE /api/v1/ui/state`).

### Describe
- **✨ Describe** writes a prompt for a picture with a vision model: Ollama, an OpenAI-compatible server (LM Studio, llama.cpp, vLLM) or a local model (SmolVLM2 2.2B / 500M in the catalog). In the Explorer, Image-to-Image and the drop dialog. `describe.*` settings; `POST /api/v1/describe`, `GET /api/v1/describe/models`.

### Citation
- `CITATION.cff` for GitHub's *Cite this repository* and the Zenodo record of each release (a test keeps its version in step with `pyproject.toml`).

### Install and update
- `update.ps1` / `update.sh` reinstall the packages and rebuild the web UI when the code is current but the install is older (patches applied with `git am`, a pull by hand), instead of saying "Already up to date". `-Check` says so too.
- New dependencies for Depth Anything 3: `einops`, `omegaconf`, `addict` (small, pure Python).

### API
- `POST /lab/fix/detect`, `POST /lab/fix/auto`, `GET /lab/detectors`, `GET /system/resolutions`.
- `POST /lab/fix/roll`, `GET /experiments/profiles`; requests take `regions`; `POST /pbr/maps` takes `method: "marigold"`.
- `POST /lab/fix/orbit` (turn the view by depth); `/lab/fix/refocus` takes `depth_base64` (a given depth, e.g. a height map) and `depth_label`; `POST /pbr/relight`, `GET /pbr/relight/presets`.
- `POST /lab/fix/redraw` (branches from another model), `GET /lab/redraw-models`; `/lab/fix/auto` takes `redraw_model` and `redraw_strength`.
- `POST /lab/fix/zoom`, `/lab/fix/paste`, `/lab/fix/upscale`, `/lab/fix/canvas`, `/lab/fix/refocus` and `GET /lab/depth-models`; branches report `sharpness` and `seam`, and take `guidance_inside` / `guidance_outside`. Lab runs no longer store their input pictures in the run's settings.

## 0.11.0 (2026-12-02)

FLUX.3, analysis maps, experiments with scripts and profiles, linked noise, settings from any image.

### Lab maps
- **Maps** (a new Lab tool) for the Lab's base settings; every map can be saved with ↓ Save and carries its settings and how to read it:
  - **Formation (settle-time map):** for every place, the step after which the model's predicted final image stops changing there; a curve of how much has settled after each step. On the run's own scale, so models and samplers compare. Also in the Explorer (*When each place settled*) and in `POST /lab/explore/start` (`settle_map_base64`, `settled`, `settle_median`).
  - **Sensitivity sweep:** CFG, steps, a LoRA's weight or a word's weight at several values (same seed). Between neighbours: pixel change and (with DINO) structural change per unit, where it changed (maps on one scale for the sweep), calm stretches and jumps (≥ 2× the median). The Taylor preview's finite difference over a whole range: where a setting matters, where a LoRA kicks in and where it breaks. Each render is saved to the gallery with its settings.
  - **Seed variance / uncertainty:** renders branched with new noise from step 0 (new seeds: what the prompt fixes and what it leaves to chance) or from later steps (what is still undecided there): per-pixel spread, the average image, DINO content spread.
  - **Guidance map:** during one render, |conditional − unconditional| at every step, weighted by its effect on the predicted image (σ·w): where the prompt pushes and when (early/middle/late maps, push per step). Batched CFG and two-call true CFG; guidance-distilled models have nothing to map.
- API: `POST /lab/sensitivity`, `/lab/variance-map`, `/lab/guidance-map`.

### Linked noise
- **`linked_noise`** (request field, 1–16): the starting noise is drawn as for the render that many times wider and taller (same seed) and averaged down. A small render then starts from exactly the coarse part of the big render's noise; at 1 it is a normal render. Works for pipelines that draw their noise through diffusers' `randn_tensor` (`linked_noise_applied` in the image's settings says whether it was).

### Scripted experiments
- **Experiment scripts:** Python files that drive GRADIENT over its API inside an experiment. Built-in ones ship with GRADIENT; yours go in `<data>/scripts/`. Gallery → *Experiments* → **Run a script…** lists them with a form for their parameters and runs them as separate processes (in a new experiment, or *Run a script here* in an open one); their output, status and *Stop* show under *Script runs*, their reports under *Files*.
- **Linked small renders** (the first built-in script): for each prompt and seed, the full render and small renders at 1/2, 1/4, 1/8… with linked and with plain noise; does each small render find its own full render among the prompt's seeds (layout, colour, DINO), against chance? Writes report.md, results.csv, summary.json and contact sheets.
- `gradient.client.Gradient`: a standard-library client for scripts and notebooks (render, image, lab, embed, experiments, files, log).
- Experiments keep **files** (`POST/GET /experiments/{uuid}/files`, exported and imported with the experiment) and take **log lines** (`POST /experiments/{uuid}/log`). The **`X-Gradient-Experiment`** header puts the jobs a request queues into that experiment, whatever is active.
- API: `GET /scripts`, `POST /scripts/{id}/run`, `GET /scripts/runs`, `GET /scripts/runs/{id}`, `POST /scripts/runs/{id}/stop`.

### Profiles: models, LoRAs, embeddings, styles
- **Model profile** (built-in script): on control prompts (faces, hands, text, straight lines, gradients, texture, counting, a neutral object), a CFG sweep (stable range, jumps, best prompt adherence with a CLIP/SigLIP model), a steps sweep (when more steps stop changing the image), formation, seed variance and the guidance map. Writes a profile card (report.md), profile.json, results.csv and sheets of maps, so models, quantizations, samplers and versions compare on the same prompts.
- **LoRA, embedding or style profile** (built-in script): renders without it and at each strength on subject prompts (LoRA weight; the embedding's weight in the prompt; where a style starts) and finds the **working range** (where it kicks in, where it jumps or loses the prompt), **where it acts** (effect maps), **leakage** onto neutral prompts (targeted vs broad), dependence on the **trigger word**, the change in **variety** across seeds, and for styles the best **position and start** (Style check). A profile card, results and sheets as above.
- Scripts' parameters can show only when they apply (`"when": {"kind": "lora"}`), and pick installed **embeddings** and **styles**. `gradient.experiments.toolkit` has the helpers the profiles use (contact sheets, heatmaps, stable ranges, DINO and CLIP/SigLIP through the API).
- The sensitivity sweep also sweeps **`style_start`** (where the styles begin).

### Image settings
- **Drop an image anywhere** on GRADIENT to read the settings inside it: GRADIENT's own (exact), A1111 / Forge / SD.Next / Civitai (`parameters` in PNGs, EXIF UserComment in JPEG and WEBP), ComfyUI (the sampler, prompts, size, checkpoint and LoRAs of the API graph) and InvokeAI. A dialog shows them with what can't be carried over (Karras schedules, hires fix, SDE samplers, models and LoRAs not installed here) and offers **Use settings**, **With a new seed**, **Send to Lab** / **Open in <tool>** and **Use as input image**. Models and LoRAs are matched to the installed ones by name; A1111 prompts load with A1111 prompt syntax, so `(word:1.2)` keeps its weight; samplers carry over for SD 1.x/SDXL-type models, flow-matching models keep their own. Dropping a file used to make the browser leave the app; the image-to-image input box still takes its own drops.
- **Every Lab image carries its settings and what it is.** The PNGs Lab tools return now have the same `grad_parameters` and A1111 `parameters` as gallery images, plus `lab_tool`, `lab_map`, the list item (word, concept, step, quantization), the result's numbers and, for the maps that need it, a note on how to read them (e.g. the Taylor sensitivity map: |∂image/∂CFG|, colours stretched between its own percentiles). This covers right-click saves, downloads and the copies kept in a Lab run's `maps/` folder; dropping such a map on GRADIENT opens its tool with those settings. Render responses carry their settings inline too.
- **Download buttons on Lab images** (hover → *↓ Save*), with names that say what they are: `gradient_taylor_sensitivity_seed1234_cfg7_sd15.png`, `gradient_attention_overlay_fox_seed5_….png`. The Taylor preview also saves the slider's prediction at the chosen CFG (with that CFG in its settings) and the signed tangent; Explorer branches have *↓ Save*.
- API: `POST /images/read-settings` (the file as the request body).

### Experiments
- **Experiments**: a research question and the runs made to answer it (Gallery → *Experiments*, or the experiment button in the header). While one is **active**, every job you queue belongs to it: renders, XYZ grids, Lab tools, Explorer branches, and jobs ArtAgents sends. Earlier images join with **Add to experiment…** in the gallery's selection bar (their whole runs: a grid joins as one). The *Experiment* filter shows its images; *Export N…* copies them to a project folder.
- Each experiment has **notes**, a status (open, done) and a folder `<data>/experiments/<name>/` with `log.jsonl`: one line per event, and for every finished job its kind, status, wait and run time, model, quantization, image count, error, and the request that queues it again. The panel turns this into a **job times by model** table (first job, which includes loading the model, apart from the median of the rest), so *Q5 vs Q8 vs the full model* shows speed next to the images.
- **Export** writes a zip: `experiment.json` (the experiment, its runs with their parameters, every image's parameters, rating, tags and notes), `log.jsonl`, `results.csv` (one row per image: model, quantization, seed, prompt, steps, guidance, scheduler, LoRAs, rating, tags) and, optionally, the images and the runs' reports. **Import** makes a new experiment from it: its notes and log, its images as gallery images in runs of their own (under `<outputs>/imported/`), and **Queue again** re-renders its logged jobs on this machine (jobs that needed an input image are skipped). Images keep their seeds, so the same jobs on another GPU, driver or quantization are directly comparable.
- API: `/experiments` (list, create, update, activate, deactivate, add/remove runs, export, import, requeue, delete); `experiment` filter in `GET /history/outputs` and `POST /projects/export`; `GET /history/facets` lists `experiments`. Runs record `experiment_uuid`.

### Models
- **FLUX.3 Image [klein]** (Black Forest Labs, October 2026): catalog entries for the step-distilled model (16 steps, no CFG) and the base model (CFG through the pipeline's guider, negative prompts). FLUX.3 ships as a *modular* diffusers checkpoint (`modular_model_index.json`); GRADIENT loads it behind its usual pipeline call, so the queue, seeds, gallery, live preview, Stop, custom sigmas, LoRAs, XYZ grids and *Tiling* (latent rolling on its packed latents) work. The prompt upsampler is left out, so prompts render as written; the text encoder's processor is loaded as tokenizer and chat template only (the full Qwen3-VL processor needs torchvision); the VAE runs in float32. Image-to-image gives FLUX.3 the input as a reference to edit (`image_as_reference`; strength doesn't apply). Quantized loading works as for other models: bitsandbytes 8/4-bit, torchao int8/fp8 or a FLUX.3 GGUF transformer file, with `+text` also for the Qwen3-VL text encoder (one component at a time through the modular loader), so FLUX.3 fits 12–16 GB cards (8-bit) or 8–12 GB (4-bit). Not yet: the Explorer (it says so) and ConceptAttention. Model folders and Hub repos with a `modular_model_index.json` are recognized as diffusers models. The catalog entries download only the diffusers parts of BFL's repo (transformer, text encoder with its tokenizer, VAE: 20.3 GB).
- **FLUX.3 GGUFs**: community GGUFs converted from BFL's weights are tagged plain `flux`, so GRADIENT took them for FLUX.1 and refused them. It now reads their tensor names: FLUX.3 base or step-distilled (refusing a GGUF of the other variant with a clear message), and FLUX.2. Hugging Face repos and file links of image-model GGUFs (flux, klein, sdxl, qwen-image…) download into the diffusion checkpoints, not the LLM folder.
- **For GGUF downloads**: catalog models whose family takes GGUF denoisers (SD 1.5, SDXL, SD 3.x, FLUX.1/2/3, Chroma, Qwen-Image, HiDream) have a *For GGUF* button next to *Download*: everything except the UNet/transformer weights (their configs stay), saved as `<name>-for-gguf` (FLUX.3: 9.2 GB instead of 20.3 GB). Such a folder renders only with a GGUF under Precision and says so. API: `without_denoiser` in `POST /models/downloads`. Hugging Face file-info links (`?show_file_info=<path>`) download that file.
- Fixed: the Models tab's catalog search matches every word, so *flux 3* finds FLUX.3 (it used to look for the exact text).

### Textures
- **PBR networks to download**: the Maps view offers the Texture Map Generator's published networks from [sandner-art/pbr-experiments](https://github.com/sandner-art/pbr-experiments) (Apache-2.0): *pbr_net m* (37 MB, much better roughness and metal on real materials) and *pbr_net v3* (4.7 MB). Downloads are checked by SHA-256; *Auto* prefers m. API: `POST /pbr/models/download`; `GET /pbr/models` lists `available`.

## 0.10.0 (2026-12-01)

0.9.1 was never released on its own: its changes (the last two sections) ship in 0.10.0.

### Textures
- **Seamless images**: *Tiling* under the size (request field `tiling`: `x`, `y` or `xy`) renders images whose left edge continues the right one and/or the top the bottom. SD 1.x/2.x and SDXL wrap every padded convolution of the UNet and the VAE around (circular padding): the whole render becomes a torus, exactly. SD3 and FLUX.1 shift the latent by a new random offset after every step and back after the last (latent rolling), so the seam is denoised like any other region; their VAE decoder wraps too. Images record `tiling_applied` and `tiling_method`; an XYZ axis `tiling` compares.
- **Tile view** in the preview panel (*Tile*): the image repeated 3 × 3 or shifted by half (the edges meet in the middle, like Photoshop's Offset), with a seam score per axis (the colour jump across the wrap edge against the steps next to it; 1 = no seam). It works on any image, so it also checks textures made elsewhere.
- **PBR maps** in the preview panel (*Maps*) and `POST /pbr/maps`: normal, 16-bit height, AO, albedo, curvature and glow from any gallery image or upload, plus roughness, metallic and the Unity (metallic + smoothness), HDRP (mask map) and glTF/Unreal (ORM) packs with a property network. It runs the Texture Map Generator's network (pbr_net, ported layer for layer: put `pbr_net_v3.pt` into `models/pbr`) with its Hybrid method (network normals plus the picture's fine detail, one Poisson solve), or a classical method without one. File names and the `_maps.json` sidecar (schema 2) follow the generator, so a set imports into Unity like its own. **Seamless** follows the image's *Tiling*: every blur, convolution and the Poisson solve then wrap around, so the maps tile exactly like the texture. A lit preview moves the light with the pointer; the set downloads as a ZIP. The albedo keeps the network's de-lit brightness with the picture's colour (v3's albedo head comes out nearly grey). The network shows in the Memory panel and is freed with the vision models.

### Memory
- **Freeing VRAM covers everything**: `POST /system/unload` used to free only the image models; the DINO and CLIP/SigLIP models loaded for metrics (`/lab/embed`, ablation, Explorer, quantization check) stayed in VRAM. It now frees image models, vision models and LLMs (after the running GPU job), and takes `targets` (`diffusion`, `vision`, `llm`, `caches`) to free one kind. The answer lists what was freed and the free VRAM before and after. Vision models are tracked like the others, so `GET /system/info` lists them too.
- **Memory** button in the header: VRAM in use, the loaded models by kind with their size, **Free VRAM**, *Unload* per kind and *Clear caches* (Explorer paths, word vocabularies, tokenizers). `GET /system/memory` gives the same report.
- Fixed: the Explorer's word suggestions could reuse the vocabulary of an unloaded model when a new text encoder got the same memory address.

### Lab
- Images with a `prompt_injection` lane record `prompt_injection_steps`, the number of steps it ran (a lane runs on steps floor(start·N) to ceil(end·N) − 1, so 0.9–1.0 of a 2-step render still runs on the last step).
- **Style check**: styles × positions (template, before, after, own chunk) × starts × seeds, rendered next to the unstyled image with the same seeds. Each variant gets a *strength* (DINO distance; 1 = as much change as a new seed), *content kept* (CLIP/SigLIP similarity with the unstyled prompt, relative to the unstyled images), *consistency* across seeds, the styled prompt's tokens and notes (missing styles or LoRA tags, a cut prompt). A scatter of strength against content kept, a sortable table, the images per variant, and a gallery run with every image, a contact sheet and the report. `POST /lab/style-check`.
- The automatic feature model (Lab tools, `/lab/embed`) now also uses a DINO model you copied into the vision folder when DINOv3 and DINOv2 small aren't installed.

### Prompts
- **Prompt injection** (SD 1.x/2.x, SDXL): a modulation lane `prompt_injection` gives chosen cross-attention layers another prompt (`replace`, or `blend` with the main one) for a step range. Presets `sdxl-style` (`up_blocks.0.attentions.1`, where InstantStyle found SDXL's style) and `sdxl-layout` (`down_blocks.2.attentions.1`), or any layer pattern. In the Lab's lane editor, with the preset *Style into SDXL style blocks*. Styles have a matching position, **Style blocks only (SDXL)**: your prompt stays as it is and only the style block reads the styled prompt (`style_injection` in the image's settings). The Style check compares it with the other positions.
- **Tokens view**: under the styles, *Tokens: 92 · 2 chunks* for SD/SDXL models, updated as you type (the tokenizer only, a few milliseconds). *Show tokens* lists each 75-token chunk, weights as colour (`red^1.3`), embedding vectors, and with plain text what is cut off after 75 tokens. With styles it shows the prompt as rendered. API: `POST /prompt/tokens`.
- **Styles** (A1111 `styles.csv`): a *Styles* row under the negative prompt picks styles by group (`CX: …`, `PX: …`; search by name or words) and applies them in order. **Import styles…** adds an A1111/Forge `styles.csv` or a JSON styles file (also the ComfyUI stylers' format) to the styles folder (`<data>/styles`, setting `paths.styles`). *Position*: **Template** (A1111: into `{prompt}`, else after the prompt), **Before** or **After** the prompt, or **Own chunk** (after a `BREAK`, so on SD/SDXL the style is encoded apart from your words). *Style from … % of the steps* adds the styles only later in the render (prompt editing), so the composition comes from your prompt. *Show the prompt as rendered* previews the final prompts with their token count and chunks; **Apply to prompt** writes them into the prompt boxes. `{red|blue}` options pick one by the seed (dynamic prompts), and `<lora:name:0.8>` tags load that LoRA (by file name or name without extension) instead of being read as words; tags for missing LoRAs are listed as `lora_tags_missing`. Images keep your prompt in `prompt` and the rendered one in `styled_prompt` / `styled_negative_prompt` (the A1111 `parameters` text has the rendered prompts, as A1111 writes them); *Use settings* restores the styles. Request fields `styles`, `style_position`, `style_start`; XYZ axes `styles` (`none`, a name, `A + B`), `style_position`, `style_start`. API: `GET /styles`, `POST /styles/import`, `POST /styles/preview`.
- **Long prompts and A1111 weights** (SD 1.x, SD 2.x, SDXL): prompts longer than 75 tokens used to be cut off after the 77th token (diffusers' limit), which silently dropped the end of long prompts and styles. They now continue in further 75-token chunks, as in A1111 and ComfyUI, broken after a comma where one is near. `(word:1.2)`, `(word)`, `[word]`, `\(` escapes and `BREAK` work as in A1111, and so do prompt editing (`[cat:dog:0.5]`, `[to:when]`, `[from::when]`) and alternation (`[cat|dog]`), switched at the right steps during the render (also in the negative prompt). `prompt_syntax` (form: *Advanced → Prompt syntax*; XYZ axis) picks how weights are applied: `a1111` (default: scale, then restore the chunk's mean), `comfy` (scale away from the empty prompt, as ComfyUI) or `plain` (the text as it is, as before). Plain prompts of at most 75 tokens render exactly as before. Images record `prompt_tokens`, `prompt_chunks`, `prompt_weights_applied` and `prompt_schedule`; a prompt that was cut has `prompt_truncated`. *Use settings* and the Explorer treat images saved before 0.10 as `plain`, so they render as they did. Lab tools that map words to token positions (attention maps, token ablation, the Explorer's word attention) read prompts as plain text.
- **Embeddings picker** (textual inversion): an *Embeddings* row under the LoRAs lists the installed embeddings with their model family (SD 1.x, SD 2.x, SDXL) and adds one to the prompt or the negative prompt. As in A1111 you can also just type an embedding's name in a prompt (ComfyUI's `embedding:name` works too): GRADIENT loads every installed embedding it finds there. SDXL embeddings (`clip_l` + `clip_g`) now load into both text encoders; A1111 `.pt` and `.safetensors` (`emb_params`) and diffusers files are read. Chips show the embeddings in use; *✕* takes one out of the prompt. An embedding for another model family is not loaded: the job's result has `embeddings_skipped` (the image's settings also the reasons), and the queue shows it, like LoRAs that don't fit, as *Not applied*. Models with a T5 or LLM text encoder (SD3, FLUX…) don't use embeddings. API: `GET /system/models/embeddings/details?model_id=`.

### Working with other apps (ArtAgents LoRA tests)
- **Job groups**: `POST /queue` takes `group`: text-to-image and image-to-image jobs with the same group save their images into one gallery run (type *Group*, one output folder, the group's name as the title in *Runs*), so a sweep of hundreds of images from another app is one run. Queueing more jobs to the same group later adds to it.
- **Tags and origin**: `tags` become gallery tags on the job's images (shown as *from the app that queued the job*), and `origin` (app, run, item…, up to 4 KB of JSON) is kept with each image (`origin` and `group` in the image's details). Retried jobs keep all three, and they survive restarts in the queue's history.
- **LoRAs that don't fit are reported**: a LoRA that matches no layer of the model (one for another model family) used to be skipped with only a console warning, so the image looked like a no-LoRA render. Now the job's result has `loras_skipped`, and the image's parameters record it.

- **Import test sweep…** (Queue panel): a sweep file exported by ArtAgents' LoRA Lab (when ArtAgents can't reach GRADIENT, or for overnight renders) is checked (model installed, each LoRA found by name or by sha256, a different file refused, a path for missing ones), queued as one group, and when the last image is done GRADIENT writes a results folder (images + `artagents-results.json`) that ArtAgents imports as a normal LoRA Lab run. *Test sweeps* in the Queue panel shows progress, the results path and *Write results now*. API: `/sweeps/preview`, `/sweeps`, `/sweeps/{id}`, `/sweeps/{id}/results`.

- **Embeddings for other apps**: `POST /lab/embed` returns L2-normalized image embeddings (DINO) or image and text embeddings (CLIP, SigLIP) from the `vision` models, for images sent as base64 or gallery ids. ArtAgents scores LoRA tests with it (fidelity, drift, leakage, and CLIP-T with a CLIP model) without installing PyTorch. *CLIP ViT-B/32* is in the model catalog (vision). Vision models copied in by hand now show their family (from `config.json`).

### API token for other computers
- `app.api_token` (or `GRADIENT_API_TOKEN`): when set, requests from other computers need `Authorization: Bearer <token>`; a browser opens GRADIENT once with `?token=<token>` (kept in an HttpOnly cookie, removed from the address). Requests from this computer never need it, so the web UI and `gradient stop` work as before; requests through a proxy count as remote.
- The console warns when GRADIENT listens beyond this computer (`--host 0.0.0.0`) without a token.

## 0.9.0 (2026-11-24)

### Explorer: travel through the model, region by region
- **Region branching**: mark a region (rectangle, brush, eraser) and branch it from any step. The model's denoised estimate at that step is noised back with new noise (or under another prompt) and only the remaining steps run, through the model's own image-to-image pipeline; outside the region the latents are copied from the original after every step, so it stays identical. Works for SD 1.x/SDXL (UNet) and FLUX/SD 3.5 (packed or plain latents); image-to-image renders too.
- **Settling map**: branches at several steps measure how much the region can still change (DINO features or pixels, relative to a completely new region), with the step window where it settles and suggested steps for big changes, variations and details. A **free estimate** from the render alone is shown next to it, with its error and spatial correlation, so its precision is measured per model.
- **Word suggestions**: the prompt's words ranked by how much they act in the region (cross-attention on UNets, ConceptAttention on FLUX/SD 3.5, ablation for any model), with alternatives from the text encoder's vocabulary, typed in, or from the local LLM.
- **Branch kinds**: new noise, word swaps (same noise, only the word differs), prompt mixes (embedding average) and LoRA weights.
- **Paths**: continue from any branch and go back along the path; trajectories are cached and paths replay exactly. Branches are saved as gallery images with their path, and *Explore…* on one continues it.
- **Where**: the Lab's new **Explorer** tool (formation strip, settling chart with a table view, words, branches); **Explore** mode in the preview panel beside the render forms; **Explore…** in every image's right-click menu.
- **Branch viewer**: opens after rendering; ← → step through the image and its branches, hold Space to flip to the reference, W wipe, D difference, M region outline, R pins the shown branch as the reference (compare branches with each other), Enter continues, Esc closes.

### Precision must fit the model
- GGUF files are matched to the model by the architecture in their header (SD 1.5, SDXL, SD 3, FLUX.1/2, Chroma, Qwen-Image, HiDream): the Precision list greys out a GGUF for another model (*other model*), and bitsandbytes/GGUF on a single-file checkpoint (*needs a model folder*). Switching to a model the chosen precision doesn't fit resets it to the model default, with a note. The Lab's quantization check offers only what fits its model.
- An explicit precision that doesn't fit is refused before loading, with the reason; a default precision (setting or manifest) that can't be used falls back to full precision (logged) instead of failing every render.
- fp8's description: faster only on GPUs with fp8, elsewhere memory savings at the same speed.

### Startup and version
- The console says which version is ready, the device (or *CPU only*), and the torch/diffusers versions; the web UI shows the version in its header. The version comes from the checkout, so it's right after `git am`/`git pull`; if the installed packages are older, both say to run the update or install script.
- **Clean Ctrl+C**: the first Ctrl+C ends the browsers' live connections (no more "waiting for connections to close"), stops a running job at its next step (marked *stopped*, retryable) and starts no new job; GRADIENT then exits with code 0 and no tracebacks. A second Ctrl+C stops at once.
- **Auto-reload mode stops cleanly too** (`GRADIENT_APP_RELOAD`): the server in the reloader's child process gets the same clean stop, Windows console handling and Stop button; the reloader ends when the server was stopped on request. uvicorn no longer re-raises Ctrl+C after stopping (the KeyboardInterrupt/CancelledError tracebacks), and once stopped GRADIENT exits right away (a Ctrl+C during Python's slow PyTorch teardown used to end with an error code).
- **Stop without Ctrl+C**: **⏻ Stop** in the web UI's header and `gradient stop` (from another terminal) stop it the same way, from this computer only. On Windows, GRADIENT handles console events itself (in their own thread) and switches Ctrl+C back on if the launcher had switched it off, which can happen in IDE terminals; closing the console window also stops it cleanly.
- **Offline notice in the browser**: open pages say *GRADIENT was stopped* or *No connection to GRADIENT* (after 2 s, so short hiccups don't flash), reconnect by themselves, say *Connected to GRADIENT again*, and offer a **Reload** when it came back as another version. Requests that fail because GRADIENT isn't running say so.
- Quieter console: the safety checker isn't loaded (and its two warnings are gone), diffusers' empty "float32 modules" notice and loading progress bars are off, the single-file config fetch shows no progress bars, and explorer batches no longer trigger diffusers' image-duplication FutureWarning.

### Other
- Lab results can hold several gallery images (the explorer's branches); data-URL images in reports are stored correctly.
- Setting `lab.explore_batch` (default 4): branches rendered together.
- `/system/info` returns `version`, `installed_version` and `install_is_stale`.
- `install.ps1`/`update.ps1` forward `-WithQuant`.

### API
- `POST /lab/explore/start`, `/lab/explore/map`, `/lab/explore/tokens`, `/lab/explore/branches`; run types `lab_explore_map`, `lab_explore_branches`.

### Tests
- Exact background lock and replay on SD; FLUX and SD3 branching with packed and plain latents; settling map, word suggestions (attention and ablation), word and mix branches; image-to-image bases; gallery saving with paths; strength rounding for both img2img conventions.

## 0.8.0 (2026-11-24)

### Quantized models
- **Precision** per render (`quantization` on every request; selector next to the model in the render forms and the Lab): bitsandbytes 8-bit / 4-bit NF4 (CUDA), torchao int8 weight-only, int8 dynamic and fp8 weight-only, or a **GGUF** denoiser file with the rest of the pipeline from the selected model. `+text` also quantizes the text encoders. Diffusers-format models are quantized while loading; single-file checkpoints are quantized in place with torchao.
- The precision is part of the loaded pipeline's identity (switching reloads), shapes the memory-mode choice, is recorded in each image's settings and PNG metadata (`Quantization: …`) and restored by *Use settings*.
- `quantization` works as an **XYZ grid axis**; cells are grouped so each precision loads once.
- LoRAs load on top of quantized models; the exact Taylor JVP runs through torchao and GGUF weights.
- Unavailable options say why (backend not installed, needs an NVIDIA GPU). GGUF files in the checkpoints folder are offered as precisions and no longer listed as models.

### Lab: Quantization check
- Renders the Lab settings with the reference and up to four precisions on the same seeds and reports weight sizes, load time, seconds per image, peak GPU memory, PSNR, SSIM, DINO feature distance, **relative change** (feature distance divided by the distance between two reference seeds) and the **Taylor tangent agreement** with the reference, with a verdict per precision, reference | quantized | difference strips and an overview grid. Saved to the gallery as a Lab run.

### Install
- `install.ps1 -WithQuant` / `./install.sh --with-quant` (also forwarded by the update scripts) install bitsandbytes, torchao and gguf.
- New setting `performance.default_quantization` (default `none`).

### API
- `quantization` on generation and Lab requests; `GET /system/quantization`; `POST /lab/quantization-report`.

### Tests
- Spec parsing, availability, torchao renders with LoRA and exact JVP, a GGUF denoiser built from the test model, quantized weight sizes, and the full report.

## 0.7.0 (2026-11-24)

### Rendering
- **Preview panel** beside the Text-to-Image and Image-to-Image forms (below them on narrow screens): **Live** shows the running render step by step and then the result large, **Compare** wipes between two results (click a thumbnail for A, Shift+click for B), **Batch** shows every image of the newest job. Thumbnails: click to show, double-click for the viewer, `[` / `]` to step.
- **Live previews**: each step's latents become an estimate of the finished image (from two consecutive steps of Euler-type samplers, k-diffusion and flow matching alike), mapped to RGB with a linear projection fitted once per model by encoding a colour chart with its own VAE, so SD 1.5, SDXL, SD3, FLUX.1 and custom VAEs need no hand-made constants. Published at most every 0.25 s plus the last step; `GET /queue/{id}/preview`; setting `performance.live_preview`.
- **Send to Lab** from the render forms, the preview panel, the viewer and right-click menus.

### Desktop-style interaction
- **Right-click menus** for gallery tiles (and selections), thumbnails, the large preview, the viewer image and queue jobs: open, use settings (with or without the seed), use as input, send to Lab, rating, favourite, copy prompt/seed, download, show the run, export to a project, delete (two clicks); queue jobs: run next, retry, stop/cancel, use settings.
- **Back button**: the mouse's back button, Alt+Left and the browser's Back/Forward move through the app's own history: closing the viewer or the queue drawer, previous tab, previous gallery view. The tab is in the address (`#gallery`), so a reload keeps it.

### Fixes
- **Taylor preview with custom models**: "expected mat1 and mat2 to have the same dtype (float vs Half)". The JVP sampler now keeps every UNet input in the UNet's weight dtype (a float32 text encoder next to an fp16 UNet caused it), decodes in the VAE's actual weight dtype, and doesn't try to upcast an offloaded VAE. If the exact JVP still fails, `auto` falls back to finite differences and says why (`note`); the log has the traceback.
- The Lab's DINOv3 fallback message explains how to get access (request it on Hugging Face, then download it in the Models tab with a token).

### API
- `GET /queue/{id}/preview`; `progress.preview` / `progress.preview_step`; jobs include their `payload` (input images left out).
- Taylor responses include `note`.

### Tests
- Mixed-dtype JVP (fails with the old sampler), the Taylor fallback, live preview plumbing, the denoised estimate, the fitted projection; frontend tests for navigation history, Send to Lab and the job menu.

## 0.6.0 (2026-11-23)

### Project folders (Kurator, ArtAgents, digiKam)
- **Export** gallery images (a selection, or everything the current filters show) into a project folder: copies of the images, an XMP sidecar per image (`name.png.xmp`: tags, rating, prompt, `Projects/<name>`, optional `GRADIENT/Model/...` and `GRADIENT/Type/...` keywords, in the layout Lightroom, digiKam and Kurator use) and `gradient-project.json`. Optional prompt caption files (`name.txt`); caption files from other tools are never overwritten. Hard links instead of copies on request.
- **Sync** reads a project folder back: keywords added by another program become tags with source `xmp` (and are removed again when removed there; your own tags are never touched), changed `xmp:Rating` values become ratings, and caption files become captions under a label of your choice, one per label, so several captioners can be kept and compared. Files renamed by another tool are found by their content. Exporting again into a project syncs first.
- Gallery: a *Projects* view (sync with a caption label, show a project's images, forget, add an existing folder), a *Project* filter, and *Export* for selections and for the current view.
- Viewer: imported tags show their source and can be removed; captions and the projects an image is in are listed.
- Toasts appear bottom-left while the viewer is open, so they don't cover its details.

### API
- `/api/v1/projects`: list, export, sync, open, forget.
- `GET /history/outputs?project=<uuid>`; image details include `captions` and `projects`; facets include `projects`. Bulk `remove_tags` removes a tag from every source.
- New setting `paths.projects` (default `<data>/projects`), env `GRADIENT_PROJECTS_DIR`.

### Database
- New tables `projects`, `project_items` and `output_captions` (created on start).

### Tests
- Sidecar round trip; export → edits as Kurator/ArtAgents/digiKam would make them → sync → re-export → removal → forget/reopen; export by filter and the error cases.

## 0.5.0 (2026-11-23)

### Rendering and queue
- **Render queue**: Text-to-Image and Image-to-Image queue their work and return at once, so you can keep changing settings and queueing. *Batch count* repeats a job (with a fixed seed, job *i* uses `seed + i`); *One job per line* renders a list of prompts. XYZ grids and Lab tools go through the same queue (Lab requests first), so one GPU job runs at a time.
- **Queue panel** in the header: progress of the running job with **Stop** (between sampler steps), waiting jobs with run next / up / down / remove, finished jobs with **Gallery** and **Retry**. Live over server-sent events, with a polling fallback.
- The queue survives restarts: jobs are kept in the database (without input images), and jobs that were unfinished at shutdown come back as failed and retryable.
- New render form for both tabs: prompt with Ctrl+Enter, LoRAs with weight sliders, size presets with swap, seed dice, images per job and batch count, custom sigmas and embeddings under *Advanced*. Finished renders show as tiles under the form; a notice with **View** appears when a render finishes while you're on another tab.
- **LoRA hot-swap**: LoRAs stay loaded as named adapters per model. Changing weights, switching back to a LoRA you've used or rendering without LoRAs no longer reloads anything (the image without LoRAs is bit-identical to a plain render). Least recently used LoRAs are unloaded beyond `performance.max_loaded_loras` (default 6).

### Gallery
- **Gallery** tab for everything GRADIENT has rendered: search prompts and notes, filter by model, type, rating, tag and favourites, sort by date or rating, adjustable tile size, infinite scrolling. Star ratings, favourites, tags and notes; Shift/Ctrl selection with bulk rate, favourite, tag and delete. A *Runs* view lists renders, grids and Lab runs with status and errors.
- **Viewer** with keyboard shortcuts (←/→, 1–5, F, I, Delete, Esc), details, tags and notes. **Use settings** (optionally with a new seed) restores the model, prompt, LoRAs and every other setting into the form; **Use as input** sends the image to Image-to-Image; **Open in Lab** copies the settings to the Lab.
- **Lab results are saved** as runs (image, maps and `report.json`) and appear in the gallery.
- Deleting moves files to `<outputs>/.trash/<run>/`. Thumbnails are WebP files cached in `<outputs>/.thumbs`.
- PNGs also carry an A1111-style `parameters` text (prompt, negative prompt, steps, sampler, CFG, seed, size, model, LoRAs), which image managers and taggers can read.

### API
- `POST/GET /api/v1/queue`, `GET /queue/events` (SSE), `/queue/{id}` with `cancel`, `move`, `retry`; `DELETE /queue/finished`.
- `/api/v1/history/...`: outputs with filters and paging, single output with `PATCH`/`DELETE`, bulk actions, image and thumbnail files, facets, runs.
- Generation responses include `run_uuid` and each image's `output_id`; a job stopped from the queue returns `409`.

### Database
- Older databases upgrade on start: new gallery columns (`favorite`, `notes`, `model_id`, `prompt`, `seed`, `width`, `height`) are added and filled from the stored parameters; old comma-separated tags move to the new `output_tags` table (each tag has a source and an optional confidence, ready for tags from other tools). New `queue_jobs` table.
- SQLite runs in WAL mode with a busy timeout, and sessions roll back cleanly when a job is cancelled.

### Tests
- 13 new backend tests: queue submit, seed steps, cancel, reorder, retry, SSE, Lab runs in the gallery, PNG metadata, gallery browse/filter/edit/delete, the upgrade of an older database, and LoRA caching (no reloads, eviction, LoRA off gives an identical image). Frontend unit tests for the queue state, gallery filters and *Use settings*.

## 0.4.0 (2026-10-30)

### Lab
- **ConceptAttention** for multi-modal DiTs (FLUX.1, FLUX.2, SD3/3.5), after Helbling et al., ICML 2025. Concept words run as extra tokens through the double-stream blocks with the text stream's weights. Maps are the softmax over concepts of image·concept attention outputs, averaged over chosen blocks and steps, with a segmentation view. Forward hooks only read activations, so images are bit-identical to normal renders. `POST /api/v1/lab/concept-attention`; `GET /api/v1/lab/layers` reports `concept_blocks`.
- The Lab's attention tool picks ConceptAttention or cross-attention from the model family, with a manual switch.
- Fixed: the cross-attention results crashed the page when the prompt contained a word twice (e.g. "a ... a ...").

### Other
- Models added by hand (diffusers folders) now report their pipeline and family in the Models API.
- Log files are written to the project's `logs/` folder even when the server starts from another directory (previously logging fell back to the console with an error).

### Tests
- Tiny random FLUX.1, SD3.5-style (QK-norm, dual attention) and FLUX.2 [klein] (Qwen3) pipelines for offline tests.
- A consistency test feeds the prompt's own tokens in as concepts and checks that the concept stream reproduces the model's text-stream attention outputs in every block (fp32, within 2e-5), for all three families.

## 0.3.0 (2026-10-30)

### Lab
- New **Lab** tab with shared base settings and four tools; also available through the API (`/api/v1/lab/*`).
- **Taylor preview**: exact derivative of the image with respect to CFG by forward-mode autodiff through the whole sampler (SD 1.x/SDXL), or finite differences for any family. A slider previews nearby CFG values instantly, and *Render exact* reports how much of the real change the prediction captured.
- **Structural modulation lanes** (`modulation` field on every generation request): switch or blend the prompt, change guidance, scale chosen attention layers, or change a LoRA weight for part of the denoising run. The UI has presets, a lane editor with a timeline, and a baseline comparison with the same seed.
- **Attention maps**: a recording attention processor computes explicit probabilities only on the selected cross-attention layers and steps (SD 1.x/SDXL); other layers and steps keep the fast kernels.
- **Token ablation**: leave-one-word-out (word removal for any model, embedding masking for SD 1.x/SDXL) scored by DINOv3 ViT-S/16 patch and CLS distances, falling back to DINOv2-small when DINOv3 isn't available.
- `GET /api/v1/lab/layers` lists a model's attention layers and suggests patterns.
- New model type **vision** (folder `vision/`) with DINOv3 ViT-S/16 (gated) and DINOv2-small in the catalog (37 entries).

### Updates and UI
- `update.sh` / `update.ps1`: update to the newest release tag (or `--main` / `-Main`), then re-run the installer. `--check` / `-Check` only reports. If tracked files have local changes, the scripts list them and stop instead of overwriting them.
- `config/config.yaml` is no longer tracked, so updates never touch personal settings; start from `config/config.example.yaml`.
- XYZ grid: the model is picked from a dropdown (with *Use these* recommended settings) like the other tabs, `model_id` can be an axis (cells are rendered grouped by model so each model loads once), and the scheduler is a dropdown.
- Restored the Tailwind 3 default border color (Tailwind 4 had made unstyled borders black).

### Tests
- 16 new backend tests: JVP against finite differences, sampler parity with the pipeline, all lane types and their errors, the Lab endpoints, DINOv2/DINOv3 features on tiny random encoders. Frontend unit tests for the Taylor composition, lane rules and layer globs.

## 0.2.0 (2026-10-30)

### Install & models
- One-command installers (`install.sh`, `install.ps1`) that detect the GPU and install the matching PyTorch build (CUDA 13.2, legacy CUDA 12.6 for older GPUs/drivers, MPS, CPU); `run.sh` / `run.bat`.
- New **Model Manager**: verified catalog (`config/model_catalog.yaml`, 35 entries), downloads from Hugging Face repos/files and direct URLs (Civitai) with progress, cancel and resume, gated-model guidance, local inventory with delete. UI tab, REST API (`/api/v1/models/*`) and CLI (`gradient models ...`).
- `gradient` command (`serve`, `info`, `models`); the API serves the built web UI, so the app runs on one port.
- `gradient serve --open` opens the browser once the server is ready; without a built UI the start page explains how to build it. `run.bat` keeps its window open on errors (PowerShell: `.\run.bat`).

### Generation
- Any diffusers family (SDXL, SD 3.5, FLUX.1/2, Qwen-Image, Z-Image, Chroma, Sana, Krea 2, ...) instead of SD 1.5 only; single-file checkpoints are auto-detected.
- Image-to-image shares weights with the loaded text-to-image pipeline.
- Real custom sigma schedules; scheduled CFG (`linear`, `cosine`, keyframes); scheduler compatibility checks.
- Per-image seeded generators: every logged seed reproduces its image.
- Memory modes (auto / gpu / balanced / low / minimal) and optional attention backends.
- GPU work no longer blocks the server; LLM calls run off the event loop.
- Parameter sensitivity rewritten as central finite differences with a heatmap (the old prototype returned a constant map).
- XYZ grids keep one seed across cells and log cell outputs under the grid run.

### Stack
- Python ≥ 3.11; torch 2.15, diffusers 0.42.1, transformers 5.22, huggingface_hub 2.4, accelerate 1.15, peft 0.21, FastAPI 0.162, SQLAlchemy 2.1, llama-cpp-python 0.3.36 (optional `[llm]` extra).
- PEP 621 `pyproject.toml` (works with uv, pip and Poetry 2); stale `poetry.lock` removed.
- Frontend: SvelteKit 3, Svelte 5.57, Vite 8, Tailwind 4.3, TypeScript 6, ESLint 10, Storybook 10, Vitest 5.
- Fixed: startup crash from the removed `pkg_resources` module; presets endpoints under FastAPI 0.162; ResourceManager eviction crash; fp16 variant requested for models that have none.
- Tests: 52 offline backend tests (tiny random SD pipeline + fake Hugging Face Hub) and frontend unit/story tests; CI runs both.
- The `patch_peft*.py` scripts are obsolete and moved to `scripts/legacy/`.
