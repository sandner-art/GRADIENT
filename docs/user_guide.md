# GRADIENT User Guide

Installation and model downloads are covered in the [README](../README.md). This guide covers using the workbench.

## Rendering, the queue and the gallery

**Queueing.** *Text-to-Image* and *Image-to-Image* don't wait for the render: **Queue** (or Ctrl+Enter in the prompt) adds jobs and you can change settings and queue more straight away. *Batch count* queues the same settings several times (with a fixed seed, each job uses the next seed; with an empty seed each gets a random one). Tick *One job per line* to render a list of prompts, one job per line. *Images per job* makes several images in one pass, which is faster on a big GPU but needs more memory.

**Preview panel.** On wide screens the render tabs show a large panel beside the form (below it on narrow ones):
- **Live** follows the newest job: while it renders you see the image develop (an estimate of the finished image at each step, cheap enough for every step; turn it off with `performance.live_preview: false`), then the result. Click a thumbnail in the strip to show it instead (*Follow newest* goes back), double-click for the viewer, and `[` / `]` step through the results.
- **Compare** shows two results with a wipe slider: click a thumbnail for A, Shift+click for B.
- **Batch** shows every image of the newest finished job.
- **Fit** switches between fitting the panel and full size.

**Send to Lab** (next to *Queue*, in the preview panel, the viewer and right-click menus) copies the settings into the Lab's shared settings and opens the Lab. The Lab uses one LoRA and a constant guidance value, so extra LoRAs, scheduled guidance and custom sigmas are left out (the notice says so).

**Right-click menus.** Right-click an image (gallery tile, thumbnail, the large preview, the viewer) for *Open*, *Use settings* (with or without its seed), *Use as input*, *Send to Lab*, a star rating, favourite, *Copy prompt* / *Copy seed*, *Download*, *Show its run*, *Export to a project…* and *Delete* (click twice). Right-click a selection in the gallery for the same actions on all selected images, and a queue job for *Run next*, *Retry*, *Stop*/*Cancel*, *Use settings* and *Send to Lab*. Esc or a click elsewhere closes the menu.

**Back button.** The mouse's back button, Alt+Left and the browser's Back go back inside GRADIENT: they close the image viewer or the queue drawer and return to the previous tab or gallery view (Forward works too). The tab is part of the address (`#gallery`), so reloading keeps it.

**The Queue panel** (header button; the dot is green while connected, a spinner and a thin bar show the running job) lists the running job with **Stop**, the waiting jobs (⤒ run next, ▲/▼ move, ✕ remove) and finished jobs (**Gallery** opens their images, **Retry** for failed or stopped ones). Lab tools and XYZ grids also go through the queue, and Lab requests run before waiting renders. Finished renders show as tiles under the form; when you're on another tab, a notice with **View** pops up.

**Gallery.** Every image GRADIENT saves is here: renders, grid cells and Lab results. Search prompts and notes, filter by model, type, rating, tag or favourites, sort by date or rating, and change the tile size. Hover a tile to favourite or rate it. Click a tile to open the viewer; with the checkbox, Ctrl+click or Shift+click you select several, then rate, favourite, tag, view or delete them together. *Runs* lists the renders, grids and Lab runs with their status; *Open* shows a run's images.

**Viewer keys:** ←/→ previous/next, 1–5 rate (0 clears), F favourite, I details, Delete twice to delete, Esc close. From the viewer:
- **Use settings** puts the image's model, prompt, size, steps, guidance, sampler, LoRAs and seed into *Text-to-Image* (**…with new seed** leaves the seed empty).
- **Use as input** loads the image into *Image-to-Image* with its settings.
- **Open in Lab** copies the settings into the Lab.

Deleted images go to `<outputs>/.trash/<run>/`, not straight to the recycle bin; empty that folder when you're sure.

**Metadata.** Each PNG carries the full settings as JSON (`grad_parameters`) and an A1111-style `parameters` text (prompt, negative prompt, steps, sampler, CFG, seed, size, model, LoRAs). Image managers, taggers and other UIs that read A1111 metadata can show and search them.

### Reading settings from an image file

Drop an image file anywhere on GRADIENT. It reads the settings inside: GRADIENT's own, A1111 / Forge / SD.Next and Civitai downloads (PNG text, or EXIF in JPEG and WEBP), ComfyUI (the sampler, prompts, size, checkpoint and LoRAs of the workflow) and InvokeAI. The dialog lists them and what can't be carried over: a Karras schedule, hires fix, an SDE sampler, a model or LoRA that isn't installed here (models and LoRAs are matched by name; an unmatched model keeps the current one). Then:
- **Use settings** (or **With a new seed**) loads them into Text-to-Image;
- **Send to Lab** loads them into the Lab; for a Lab image it says **Open in <tool>** and opens the tool that made it;
- **Use as input image** puts the file into Image-to-Image (with its settings, if any).

A1111 prompts load with A1111 prompt syntax, so `(word:1.2)` keeps its weight. Samplers carry over for SD 1.x / SDXL-type models; flow-matching models (FLUX, SD 3.5, Qwen-Image…) keep their own sampler. Dropping onto Image-to-Image's input box still sets the input image directly.

### Experiments

An experiment collects the runs that answer one question ("Does Q5_K_M keep the detail of the full FLUX.3?"), with your notes and a log. Start one in the header (the *Experiment* button: a name, **Start**) or in Gallery → *Experiments* (with the question). While it is **active** (green in the header), every job you queue belongs to it: renders, XYZ grids, Lab tools, Explorer branches and jobs from ArtAgents. **Stop** ends that; jobs then belong to no experiment. Images made earlier join with **Add to experiment…** in the gallery's selection bar (or right-click a selection when one is active); a grid or Lab run joins as a whole.

In Gallery → *Experiments*, **Details** shows:
- **Notes and findings**, saved with *Save notes*;
- **Job times by model**: per model and quantization, the jobs, images, the first job (it usually includes loading the model), the median of the others and the time per image. Compare the medians;
- the **runs** (*show* opens a run's images, *remove* takes it out of the experiment; it stays in the gallery);
- the **log**: created, activated, every finished job (status, images, run and wait time, errors), notes edited, exports and imports.

*Show images* (or the *Experiment* filter in the Images view) shows its images, for rating, tagging, the viewer or *Export N…* to a project folder. **Mark done** closes it (and stops it collecting); done experiments are hidden until you tick *Show done*. **Delete** removes the experiment only: its runs and images stay in the gallery, its folder on disk.

**Export with images** downloads a zip (also kept in the experiment's `exports/` folder) with `experiment.json`, `log.jsonl`, `results.csv` (one row per image, for a spreadsheet) and the images; *without images* leaves the images out. **Import a zip…** on another computer (or later) makes a new experiment with the notes, the log and the images, marked *imported*. **Queue again** queues its logged jobs here with the same requests and seeds (jobs that started from an input image are skipped), so you can compare the same experiment on another GPU, quantization or GRADIENT version. Logs and exports live in `<data>/experiments/<name>/`.

A typical comparison: start *FLUX.3 Q5 vs full*, render your test prompts with fixed seeds at *Precision: auto*, then again with the Q5 GGUF and the Q8 GGUF (or one XYZ grid with a *quantization* axis), and open *Show images*: the same seeds side by side, with the timings in *Details*.

### Scripted experiments

A script is a Python file that drives GRADIENT through its API inside an experiment: it renders, measures and saves its report (Markdown, CSV, pictures) into the experiment's files. Starting a script first frees what earlier work left loaded and the script doesn't name: image models other than its own, the vision, depth and PBR models, LLMs and the Explorer's caches (VRAM, and RAM for offloaded weights; the experiment's log says what was freed). Not while another script runs; `performance.free_memory_before_experiments: false` turns it off.

**Every run records what it ran on**: the date and time; GRADIENT, Python, PyTorch, CUDA, diffusers and the other packages' versions; the OS, CPU, RAM, the GPU(s) and their VRAM; the performance settings; Kaggle or Colab when it runs there; an anonymous machine id (the same on one computer; its name isn't stored); the script's version; and the models, LoRAs and embeddings its parameters name, **identified** beyond their names: the Hugging Face repo and revision they were downloaded from, the sha256 and AutoV2 hash (the short hash Civitai and A1111 show) of a single file, a fingerprint of a folder (its files and configs). Files are hashed once (cached by size and date). At the end it adds the time, the number of renders and seconds per render, and the peaks: VRAM used on the GPU and by PyTorch, RAM of GRADIENT and of the script, the least RAM left free. It all goes into the experiment's log and a `run-<time>-<script>.json` under *Files* (so an export carries it, and runs from different machines can be told apart); *Script runs* shows it in two lines. A script reads it with `ctx.run_info()` (the built-in scripts put it at the top of their reports). Gallery → *Experiments* → **Run a script…** lists the scripts with a form for their parameters; **Run in a new experiment** starts one (named after the script), *Run a script here* (in an experiment's details) runs it there. A script runs as a separate process: its output and status show under *Script runs* (with **Stop**), its files under *Files* (*view* shows reports and tables), and the experiment's log gets its start, end and messages. The experiment's export carries the files.

**Linked small renders** (built in) tests whether small renders can preview seeds. For each prompt and seed it renders the full image, then small ones at 1/2, 1/4, 1/8… of the size with *linked noise* (the full render's starting noise, averaged down) and, as a control, ordinary small renders of the same seed (at the first factor by default; they show chance level). Each small render is compared with all the prompt's full renders by brightness layout, colour layout, **spatial DINO** (a vision model's features cell by cell on a grid: what is where; a single DINO vector per image mostly says what is in it, which a prompt fixes, so it hardly tells seeds apart) and the three **combined**. Its own full render's rank says whether it previews its seed: first (*top-1*, chance 1 / seeds), among the first *k* (*top-k*: how often the right seed is among the few a preview would keep) and the mean reciprocal rank, each with chance and a 95% interval, overall and **per prompt**, with the median render times. Many different prompts tell more than many seeds of a few (the default is 8 × 8). Set *Full size* to the model's own size (512 for SD 1.5, 1024 for SDXL and FLUX); renders: prompts × seeds × (1 + factors + controls). Version 2 of the script; reports of version 1 had one DINO vector per image and top-1 only.

**On Kaggle or Colab.** `notebooks/GRADIENT_cloud.ipynb` runs experiment scripts on a cloud GPU: it installs GRADIENT, starts it headless (the notebook drives it through the API; no web UI, which Colab's free tier doesn't allow), downloads the models, runs the jobs and exports each experiment as a zip; import it at home (*Import* above the experiments) to compare with local runs (the run info says Kaggle or Colab and the GPU). Kaggle's *GPU T4 x2* runs one GRADIENT per GPU, so two experiments at once; *Save Version → Save & Run All* runs it unattended. A T4 has 16 GB and no bf16: SD 1.5 and SDXL run as usual (fp16), FLUX-type models fall back to fp16 there (try a small run first, or a GGUF / 8-bit precision); the two GPUs don't add up to one 32 GB GPU. The notebook's steps are in `gradient.cloud` (`start`, `download`, `run`, `run_all`, `export_all`), usable from any notebook or script.

**Prompt upsampler** (built in) measures whether upsampled prompts make better images, and what they cost. Each short request is rendered as written and as each upsampler rewrote it (FLUX.3's upsampler; others given its system prompt, e.g. a plain Qwen3.5 to see what the fine-tune adds), with the same seeds. Measured against the request (what was asked): **adherence** (a CLIP or SigLIP model's similarity of the image to the request), **variety** between seeds (spatial DINO: do detailed prompts fix the composition?), quoted text kept, and the upsampler's time and length; gains are paired (same request and seed) with 95% intervals, overall and per request, with sheets and all prompts (prompts.md). The upsamplers run first and are unloaded before rendering. The Kaggle notebook has it as a preset.

**Compare profiles…** (above the experiments) puts the cards of any model, LoRA, embedding and style profiles side by side, one column each (up to four); the values that differ are coloured.

**Model profile** (built in) gives an unknown model (or a quantization, a sampler, a new version) a profile card from control prompts: faces, hands, text, straight lines, gradients, texture, counting and a neutral object. Per prompt it runs a CFG sweep (the stable range, where it jumps, and with a CLIP/SigLIP model the range of best prompt adherence), a steps sweep (the step count after which more steps change the image by at most 20 %), formation (how early it settles), seed variance and the guidance map. The card takes the median over the prompts; the sheets show each prompt's render and maps. About 20 renders per prompt with the defaults; untick or empty what you don't need.

**LoRA, embedding or style profile** (built in) finds how to use one with a model. Pick *What to profile*; the form shows that kind's fields. On *subject prompts* (where it should act; give the LoRA's subject) it renders without it and at each strength, same seed: the LoRA's weight, the embedding's weight as `(name:w)`, or for a style where in the run it starts (0 = strongest; SD 1.x/2.x and SDXL). The card gives the **working range** (from where it visibly kicks in to where it jumps or loses the prompt), **where it acts** (targeted on the subject, or broad like a style, measured against *neutral prompts* it shouldn't change), the effect **without the trigger word** (LoRAs), the change in **variety** across seeds, how much of the prompt is kept (with a CLIP/SigLIP model) and, for styles, the best position and start from the Style check (needs a DINO model). The sheets show the image without it, at the usual strength, where it acts, and every strength.

**PBR maps × diffusion** (built in) tests how well a model makes a new light natural, and what the maps add. It renders a picture from the prompt (or takes a gallery image by its id), makes its PBR maps and relights it with each light preset (the picture or its albedo). Each relit image is then made natural in two ways: image-to-image at each strength, and the Explorer with the structure kept, branching from each start. Per result it measures **light kept** (how much of the relight's broad brightness change survives: 1 all, 0 undone), **structure** (edge correlation with the picture), **detail** and **change**, and names the method that keeps the most light with the structure at 0.8 or more. With the height map as depth it also refocuses each relit image (high = near) and turns the view by the given angles, the uncovered part redrawn by the model's own inpaint pipeline or the inpainting model you name, with the seam score. About 8 renders per preset with the defaults.

**Your own scripts** go in the folder shown under the script list (`<data>/scripts/`). They run with your user's rights, like any Python program: only put scripts you trust there. A minimal one:

```python
"""CFG ladder: one seed at several CFG values

Renders the prompt at each CFG and saves a strip."""

PARAMETERS = {
    "model": {"type": "model", "required": True},
    "prompt": {"type": "text", "default": "a lighthouse at dusk"},
    "values": {"type": "floats", "default": [3, 5, 7, 9]},
}


def run(ctx, model, prompt, values):
    from PIL import Image

    images = []
    for i, cfg in enumerate(values):
        r = ctx.render(model_id=model, prompt=prompt, seed=1, guidance_scale=cfg)
        images.append(r["image"])
        ctx.progress(i + 1, len(values), f"CFG {cfg}")
    strip = Image.new("RGB", (sum(im.width for im in images), images[0].height))
    x = 0
    for im in images:
        strip.paste(im, (x, 0))
        x += im.width
    ctx.save("strip.png", strip)
    ctx.log("Saved the strip")
```

Parameter types: `text`, `lines`, `int`, `float`, `bool`, `ints`, `floats`, `choice` (with `options`), `model`, `lora`; with `label`, `default`, `help`, `min`, `max`, `required`. `ctx` has `render(**settings)` (returns `image` as PIL, `png`, `output_id`, `seed`, `parameters`), `save(name, text | bytes | PIL image | dict)`, `log(message)`, `progress(done, total, what)`, `print(...)` and `client` (the full API: `lab(...)`, `embed(...)`, `image(id)`, …). Run one by hand with `python -m gradient.experiments.runner my_script.py --experiment <uuid> --params '{"model": "sd15"}'`. From your own Python, `gradient.client.Gradient` is the same client: `start_experiment(...)` makes everything it queues belong to that experiment.

### Project folders: Kurator, ArtAgents, digiKam

A project folder hands gallery images to other tools and takes their work back. **Export** in the gallery (in the bulk bar for selected images, or *Export N…* in the toolbar for everything the current filters show) copies the images into a folder, by default `data/projects/<name>`:

- `0012_t2i_…_seed5.png`: the image, with its PNG metadata;
- `0012_t2i_…_seed5.png.xmp`: an XMP sidecar with your tags, the rating, the prompt, `Projects/<name>` and (optional) `GRADIENT/Model/<model>` and `GRADIENT/Type/<kind>` keywords;
- `gradient-project.json`: which file is which gallery image and what GRADIENT wrote.

The folder is flat, so tools that read one folder work directly. A caption file (`name.txt`) with the prompt is written only if you ask for it (dataset style), and a caption file another tool wrote is never overwritten.

**Kurator.** Add the folder (or a folder above it) as a source. *Settings → XMP sidecars → Import keywords* turns GRADIENT's keywords into tags, and `Projects/<name>` puts the images in that Kurator project. To send tags back, tick *Also update sidecars of other programs* and use *Write sidecars now*: Kurator then adds its keywords to GRADIENT's sidecars and keeps everything else. (Kurator has no ratings; digiKam and Lightroom write `xmp:Rating`, which GRADIENT reads.)

**ArtAgents.** In the *Captions* tab, load the folder and generate captions. They are saved next to the images as `name.txt`. ArtAgents can also render through GRADIENT (Image Generation tab, and LoRA Lab test sweeps): its jobs show in the queue as *ArtAgents · …*, a sweep's images land in one gallery run (type *Group*) and carry an `ArtAgents/LoRA test/<name>` tag. A LoRA that doesn't fit the model (another model family) is reported back instead of quietly rendering without it.

**Test sweeps as files** (ArtAgents can't reach GRADIENT, e.g. another computer, or you want to render overnight): in ArtAgents, LoRA Lab → Test Sweep → *Export sweep for GRADIENT* writes a `.lora-sweep.json`. Here, Queue → **Import test sweep…** shows the model, the image count and each LoRA: ✓ the same file (by sha256, also when renamed), ? found by name only, ✗ missing or a different file (type the path to the right file and *Check again*). **Queue all** renders it as one gallery run. When the last image is done, GRADIENT writes a results folder (`<outputs>/sweeps/<run>-<id>/`, *Copy results path* under *Test sweeps* in the Queue panel; *Write results now* writes what is finished so far). In ArtAgents, *Import GRADIENT results* with that folder makes it a normal LoRA Lab run for grids, votes and metrics.

**Metrics for ArtAgents.** ArtAgents' LoRA Lab can score test runs with GRADIENT's vision models (`/lab/embed`), so it needs no PyTorch of its own: DINO (DINOv3 or DINOv2 from the Models tab) for fidelity to the training images and drift, CLIP ViT-B/32 (Models tab, *vision*) also for prompt adherence. The Models tab shows each vision model's family (*clip*, *dinov2*…), also for models you copied into the `vision` folder yourself.

**Sync** (Gallery → *Projects*) reads the folder back:
- keywords another program added become tags marked `xmp`; keywords removed there remove those tags again. Your own GRADIENT tags are never removed by a sync;
- a changed rating becomes the image's rating;
- caption files become captions under the *Caption label* (default `artagents`). One caption is kept per label, so to compare captioners use one label each, for example sync with `artagents:llava`, caption again with another model, then sync with `artagents:qwen2.5vl`. *Also add comma-separated captions as tags* turns tag-style captions into tags under the same label;
- files another tool renamed are found again by their content; missing files and unknown images are listed.

Exporting again into the same project syncs first, then updates the copies and sidecars, so nothing the other tools added is lost. Tags show where they came from in the viewer (your tags are editable; imported ones can be removed with ×), and the viewer lists captions and the projects an image is in. *Show images* in the Projects view (or the *Project* filter) shows a project's images. *Forget* removes a project from the list but leaves the folder; *Add an existing project folder* brings it back (also after moving it).

### Quantized models (Precision)

**Precision** (next to the model in the render forms and in the Lab's base settings) loads the model quantized: smaller in memory, often a little faster, slightly different images. It is part of each render's settings, so you can render the same seed at full precision and quantized, and use `quantization` as an XYZ grid axis (`none, torchao-int8, bnb-4bit`); the grid renders all cells of one precision before loading the next.

| Precision | Memory (denoiser) | Notes |
|---|---|---|
| Full precision | 100 % | the reference |
| 8-bit (bitsandbytes) | ~55 % | NVIDIA GPUs; very close to full quality |
| 4-bit NF4 (bitsandbytes) | ~30 % | NVIDIA GPUs; a common choice for FLUX/Qwen-Image on 12–16 GB |
| int8 weights (torchao) | ~55 % | any device, also single-file checkpoints |
| int8 weights + activations (torchao) | ~55 % | faster on GPUs with int8 kernels, a little lossier |
| fp8 weights (torchao) | ~55 % | faster only on GPUs with fp8 (RTX 40xx, Ada/Hopper and newer); elsewhere it saves memory at the same speed |
| GGUF: *file* | depends on the file | pre-quantized denoiser (e.g. city96's FLUX GGUFs); put the `.gguf` in the checkpoints folder and pick the matching base model |

*Text encoders too* also quantizes T5, Mistral or Qwen text encoders (for GGUF, those get torchao int8). Precisions are checked against the selected model: GGUF files are matched by the architecture written in them (a FLUX GGUF is greyed out as *other model* for an SDXL model), and bitsandbytes and GGUF need a model folder (single-file checkpoints: torchao). If you switch to a model the chosen precision doesn't fit, it goes back to the model default and says why. A precision asked for explicitly (API, XYZ axis) that doesn't fit is refused with the reason; a *default* precision (the setting `performance.default_quantization` or a model's manifest) that can't be used falls back to full precision, with a line in the log. Unavailable options are greyed out with the reason; install the backends with `install.ps1 -WithQuant` (or `./install.sh --with-quant`). bitsandbytes needs a diffusers-format model; for single-file checkpoints use torchao. LoRAs load on top of every precision, and the Lab's exact JVP runs through torchao and GGUF weights (if it fails on another setup, *auto* uses finite differences and says so). Images record their precision in their settings and PNG metadata (`Quantization: bnb-4bit`), and *Use settings* restores it.

**Using a GGUF file.** A GGUF holds only the denoiser (the UNet or transformer); the text encoders, VAE and configs come from the model's own folder. So:

1. Download the model once. If you will only ever use GGUFs of it, press **For GGUF** instead of *Download* in the catalog: everything except the UNet/transformer weights (their configs stay), saved as `<name>-for-gguf`. For FLUX.3 that is 9.2 GB instead of 20.3 GB. *For GGUF* does not download a GGUF: such a folder renders only with one, and Precision says so while none is there.
2. Get the GGUF. For models whose GGUFs the catalog knows (FLUX.3 Image [klein] and its base), **Get a GGUF…** under Precision lists the files with their sizes; *Download* fetches one into the diffusion checkpoints folder. Otherwise add it in the Models tab with *Add from Hugging Face or URL*: paste the link to the file (its page, the `resolve`/`blob` link, or the *file info* link with `?show_file_info=`). A repo id alone only works when the repo has one file at its top level. Files of image models go to the diffusion checkpoints folder; a GGUF copied there by hand may sit in a sub-folder (`checkpoints/flux3/…gguf`).
3. Pick it under **Precision** (`gguf:<file>`). Files of another model family are greyed out; a FLUX.3 GGUF of the other variant (base vs step-distilled) is refused when it loads.

This works for SD 1.5, SDXL, SD 3.x, FLUX.1, Chroma, FLUX.2, FLUX.3, Qwen-Image and HiDream (city96's SD 3.5 and FLUX GGUFs, QuantStack's, and community FLUX.3 conversions among them). Compare files of different sizes with the XYZ grid (axis `quantization`) or the Lab's *Quantization check* below.

**Quantization check** (Lab) renders the Lab settings at full precision and with up to four precisions on the same seeds, one model load each, and reports per precision:
- weight size of each part, load time, seconds per image and peak GPU memory;
- PSNR, SSIM and the DINO feature distance to the reference; *relative change* divides that distance by the distance between two seeds of the reference, so 0.05 means "5 % of a new seed";
- the Taylor tangent's cosine with the reference's (∂image/∂guidance): near 1 means Lab measurements made on the quantized model hold for the full model.

A verdict sums it up per precision, the strips show reference | quantized | difference per seed, and the result is saved to the gallery as a Lab run.

### Fast rendering with LoRAs

LoRAs stay loaded on the model, so changing a weight, switching between LoRAs you've used, or rendering without any (*✕* removes them) needs no reloading. Up to `performance.max_loaded_loras` (default 6) LoRAs are kept per model; the least recently used one is unloaded when you go over. A LoRA must match the model family (an SD 1.5 LoRA won't apply to SDXL): a LoRA that matches no layers of the model is skipped (the finished job in the queue says *Not applied*), and a file that can't be loaded at all stops the job with an error.

For quick everyday work on modest GPUs, SD 1.5 at 512×512 with 20–25 steps, or SDXL-Turbo / LCM-LoRA models at 1–8 steps, render in seconds.

**Few-step models and LoRAs need their sampler** (Sampler, under the render settings), as their model cards say:

| Model or LoRA | Sampler | Steps | Guidance |
|---|---|---|---|
| LCM-LoRA (SD 1.5, SDXL), LCM models, DMD2 | `LCMScheduler` | 4–8 | 1–2 |
| TCD and Hyper-SD LoRAs | `TCDScheduler` (Hyper-SD also `DDIMScheduler(timestep_spacing=trailing)`) | 1–8 | as the card says |
| SDXL-Lightning | `EulerDiscreteScheduler(timestep_spacing=trailing)` | as the LoRA (2, 4, 8) | 0 |
| SDXL-Turbo | `EulerAncestralDiscreteScheduler(timestep_spacing=trailing)` or the default | 1–4 | 0 |

LCM and TCD are offered for every SD 1.x / 2.x / SDXL model (diffusers doesn't list them as compatible, but they work with any ε- or v-prediction UNet). The variants in brackets are the same samplers with the model card's option: *trailing* timesteps, or Karras sigmas (`DPMSolverMultistepScheduler(use_karras_sigmas=true)`, A1111's *DPM++ 2M Karras*; settings dropped from A1111 or ComfyUI with Karras now load it). Flow-matching models (FLUX, SD 3.5, Z-Image Turbo, Qwen-Image) keep their own sampler; their turbo versions only need the steps and guidance from their cards. The XYZ grid's `loras` axis compares LoRAs or weights side by side with the same seed.

### Prompt syntax: weights, long prompts, prompt editing

For SD 1.x, SD 2.x and SDXL models, prompts are read as in A1111:

| Write | Effect |
|---|---|
| `(word:1.3)`, `(word)`, `((word))` | more weight: ×1.3, ×1.1, ×1.21 |
| `(word:0.7)`, `[word]` | less weight: ×0.7, ÷1.1 |
| `\(` `\)` `\[` `\]` | plain brackets |
| a prompt longer than 75 tokens | continues in another 75-token chunk (the end is no longer cut off) |
| `BREAK` | starts a new chunk: what follows is encoded apart from what comes before |
| `[cat:dog:0.5]` | *cat* for the first half of the steps, then *dog* (`0.5` = fraction; `12` = from step 12) |
| `[snow:0.6]`, `[snow::0.6]` | *snow* added from 60 %, or removed at 60 % |
| `[cat\|dog]` | *cat* and *dog* on alternate steps |

CLIP reads 75 tokens at a time. Without chunking (and in diffusers) everything after the 77th token is dropped, so a long style or a long prompt lost its end. With chunks, each part is encoded on its own and the parts are joined; a chunk ends after a comma when one is among its last 20 tokens, so phrases stay together. The first chunk also gives SDXL its pooled embedding, so put what matters most early.

*Advanced → Prompt syntax* chooses how weights are applied: **A1111** scales a token's embedding and then restores the chunk's average (the default), **ComfyUI weights** scales the token's difference from the empty prompt instead (weights act more gently and more linearly), and **Plain text** sends the text as it is (cut at 77 tokens, as before 0.10). The XYZ grid has a `prompt_syntax` axis to compare them. Prompts without any of this syntax, of up to 75 tokens, render exactly as before. Other model families (FLUX, SD 3.5, Qwen-Image…) get the text as it is: their T5 or LLM encoders read long prompts by themselves.

**Tokens** under the styles shows, as you type, how many tokens the model reads and in how many chunks (*Tokens: 92 · 2 chunks*); with *Plain text* it says how many are cut off. *Show tokens* lists the tokens of each chunk: a word can be several tokens, weights show as colour and a small number, embeddings in amber, cut-off tokens struck through. It runs the model's tokenizer only, so it is instant and needs no loaded model. How much each word actually *does* in the image is a different question: Lab → Attention maps (one render) and Token ablation (one render per word) answer it.

The image's settings record what was used: `prompt_tokens` and `prompt_chunks`, `prompt_weights_applied`, and `prompt_schedule` (the prompt at each step where it changes). `prompt_truncated` marks a prompt that was cut. *Use settings* and the Explorer render images saved before 0.10 with plain text, as they were made. Attention maps, token ablation and the Explorer's word attention map words to token positions, so they always read the prompt as plain text.

### Styles

**Styles** (under the negative prompt) uses A1111 style files: a style is a name, a prompt and a negative prompt, and `{prompt}` in a style's prompt marks where your prompt goes. **Import styles…** copies an A1111/Forge `styles.csv` (or a JSON list of `name`/`prompt`/`negative_prompt`, as the ComfyUI stylers use) into the styles folder, `<data>/styles` (setting `paths.styles`); you can also put files there yourself. A collection to start with: `A1111_Styles/styles.csv` in github.com/sandner-art/ai-research. Styles are grouped by the part of their name before `:` (*CX*, *PX*, *EX*…); *Search* filters by name and by the words in them. Pick several and they apply in order (hover a chip to see its text; *✕* removes it).

*Position* decides where a style's words go:

| Position | Result for `cinematic photo {prompt} . 35mm, film` and *a cat* |
|---|---|
| Template (A1111) | `cinematic photo a cat . 35mm, film` (no `{prompt}`: after your prompt) |
| Before the prompt | `cinematic photo, 35mm, film, a cat` |
| After the prompt | `a cat, cinematic photo, 35mm, film` |
| Own chunk | `a cat BREAK cinematic photo, 35mm, film`: on SD/SDXL your words and the style are encoded apart, so the style doesn't push your words out of the first chunk |
| Style blocks only (SDXL) | the prompt stays `a cat`; the styled prompt (template) is read only by SDXL's style block (`up_blocks.0.attentions.1`), so the style changes colour, material and light but not the layout. Other models place the style after the prompt |

*Style from … % of the steps* adds the styles later in the render (prompt editing, SD/SDXL): the first steps settle the composition from your prompt alone, the style then works on light, color and texture. 20–40 % keeps the layout of the unstyled image; 0 % is the usual way.

*Show the prompt as rendered* shows the final prompt and negative prompt and, for SD/SDXL, the token count (`236 tokens · 4 chunks of 75`). **Apply to prompt** writes them into the prompt boxes and clears the styles, so you can edit the result. Style text can use the A1111 syntax above, `{red|blue|green}` options (one is picked by the seed, as with the dynamic prompts extension) and `<lora:name:0.8>` tags, which load that LoRA (also by its name without extension); a tag for a LoRA you don't have is listed as *not found*. Images keep your own prompt and the styles, so *Use settings* restores both; the PNG's A1111 text has the prompt as rendered. To compare styles, use the XYZ grid with a `styles` axis (`none, PX: Analog, CX: Dynamic`, or `A + B` for two together) and `style_position` or `style_start` on another axis, with a fixed seed.

### Seamless textures

*Tiling* (under the size) makes the image tile: **Seamless both ways** for textures and patterns, **left–right** for panoramas and friezes, **top–bottom** for vertical strips. On SD 1.x/2.x and SDXL every padded convolution of the UNet and the VAE wraps around to the other side, so the model works on a torus and there is no edge at all; nothing else about the render changes. On SD 3.5 and FLUX.1 (transformers have no padding to wrap) the latent is shifted by a new random amount after every step and shifted back at the end, so the seam keeps moving and gets denoised like the rest; check the result in the Tile view. Other model families aren't supported yet. Texture prompts work best without a horizon or a single centred object: *seamless texture of mossy cobblestones, top-down, even lighting*.

The preview panel's **Tile** view shows any image repeated 3 × 3, or shifted by half so the edges meet in the middle, with a seam score for each axis: the colour jump across the wrap edge compared with the steps right next to it. Around 1 means no visible seam, up to 2 a faint one, above that a visible seam. Repetition (the same blob every tile) shows best in the 3 × 3 view at a small size. In the Explorer, branches of a seamless SD3/FLUX render keep their latents in place, so they don't roll.

**Repairing a seam.** When a score is above 1.3 the Tile view offers **Repair the seams**: the texture opens in the Lab's Explorer shifted by half (on the axes it tiles), so its wrap edges meet in a cross in the middle, marked as the region. Branch it with *Keep the region's structure* (or let an inpainting model redraw it, *Drawn by*), **Continue from here** on the best, then **Shift back ½** (in *5 · Pan, zoom out, turn*): the texture is back in place with the seams redrawn. A render made with *Tiling* stays seamless in its branches too. The Explorer's *Shift ½* works on any picture.

### Regional prompts

**Regions** (under the prompt, Text-to-Image and Image-to-Image): up to eight boxes, each with its own prompt. **+ Region** adds one; drag on the frame to draw the selected region's box; the weight (0.1–1) sets how much its prompt rules there. At every step the model also predicts each region's prompt, and that prediction replaces the main prompt's inside the box (with a soft edge; overlapping regions are averaged). The negative prompt and the shared latents keep it one picture rather than a collage: *a quiet street* with *a red car* on the left half and *a tall tree* top right. SD 1.x/2.x and SDXL (with each region's pooled prompt); other models render without the regions and say so in the image's settings (`regions_applied`). Each region costs one more model pass per step.

### PBR maps

The preview panel's **Maps** view makes PBR maps of the image shown: **normal** (OpenGL, green up), **height** (16-bit), **ambient occlusion**, **albedo** (the colour with the light taken out), **curvature** (white = creases, black = ridges) and **glow** (lights in their own colour). With a property network it adds **roughness**, **metallic** and the packed textures engines want: *metallic + smoothness* (Unity Built-in and URP), *mask map* (HDRP) and *ORM* (glTF, Unreal, three.js). For Unreal, flip the green channel of the normal map.

**Marigold** (ETH Zürich's diffusion-based estimators, CreativeML Open RAIL++-M) is a fourth method: *Marigold Normals v1.1* for the normals (with the picture's fine detail added as in Hybrid) and *Marigold IID Appearance v1.1* for the albedo, roughness and metallic maps; the height, AO and curvature come from the normals. Download them from the Models tab → Vision; the Maps view then lists *Marigold (normals + materials)* under Network. The appearance model was trained on indoor scenes, so its materials of textures are a first guess to compare with `pbr_net m`. For Unity, see [GRADIENT as a Unity backend](unity.md).

The maps come from the Texture Map Generator's networks, published with its methods in [sandner-art/pbr-experiments](https://github.com/sandner-art/pbr-experiments) (Apache-2.0, trained from scratch on procedural data). The Maps view offers them for download: **pbr_net m** (37 MB, much better roughness and metal on real materials) and **pbr_net v3** (4.7 MB, the Unity package's network); each is checked against its SHA-256. Any other `pbr_net` checkpoint in `models/pbr` works too; *Auto* prefers m, then v3. Without one, *Classical* derives normals from the de-lit picture and AO, curvature and albedo from the height. Settings:

- **Network normals only** off (the default) is the generator's *Hybrid*: the network's shapes plus the picture's fine detail, integrated in one step so normals and height agree. **Detail** sets how much fine detail goes in.
- **Seamless**: *As rendered* follows the image's *Tiling*, so maps of a seamless render tile too; set it by hand for textures made elsewhere. Exact when both sides are multiples of 16 px.
- **Strength** scales the normal map.

The big view shows the **lit preview**: the albedo (or the picture) lit by the normal map. With one light it follows the pointer; *Height* sets how high the selected light is. Pick a map on the right to see it alone.

**Relighting.** The maps relight ordinary pictures as well as textures: choose *Picture* to light the image itself (it keeps its colours and gets the new light on top). Under the preview:
- **Lights**: up to four. *+ Light* adds a lamp; each light is a **Sun** (light from a direction, the same everywhere) or a **Lamp** (at a point: nearer places get more), with its **colour** and **intensity**. Drag a light's dot on the preview to move it, or select it and move the pointer. *Presets* has warm key with cool rim, three-point, top light, red and blue gels. **Ambient** is the light from everywhere (colour and level). **Lights wrap** makes lamps wrap around the edges: a lamp near the left edge lights the right edge too, so the relit image tiles. *As the texture* (the default) follows the set's seamless axes; *left ↔ right*, *top ↔ bottom*, *both* or *off* choose for any set. Suns light everything the same, so they always tile.
- **Maps (advanced)**: how much each map counts. *Normal depth* (0 flat, 2 twice as deep), *AO*, *Specular* highlights (with the roughness and metallic maps of a property network, or a *Roughness* where there is none), *Metallic* and *Exposure*. The defaults give the lit preview as before; *Reset the maps' values* returns to them.
- **Use as input (image-to-image)** renders the relit image at full size and puts it into Image-to-Image at strength 0.35, with the source image's settings: the model keeps the new light and makes it look natural. **Save PNG** saves it (with the lights in its settings). **Explore it** opens the relit image in the Lab's Explorer with the set's **height map as its depth**: branch the whole image (no region) with *Keep the region's structure* (forms, from about 30–50 % of the run) and the model makes the new light look natural while the light and the shapes stay; *Refocus* and *Turn* there use the height map (high = near) instead of a depth model. **Download ZIP** gives the whole set with a `_maps.json` sidecar (the painted light's direction, the packs' channels); the file names match the generator's, so the set drops into Unity next to the texture. Sets are kept in `pbr_maps` in the outputs folder.

### Embeddings (textual inversion)

Put embedding files (`.safetensors`, `.pt`, `.bin`) into `models/embeddings` or download them in the Models tab (*Embedding*). Under the LoRAs, **Embeddings** lists them with their model family; pick one and press **+ Prompt** or **+ Negative** (negative embeddings such as *EasyNegative* belong in the negative prompt). That writes the embedding's token, its file name without extension, into the prompt. Typing the name yourself works the same, as in A1111, and so does ComfyUI's `embedding:name`. The chips below show which embeddings the prompts use; *✕* removes one.

Embeddings work with SD 1.x, SD 2.x and SDXL models, and each one only with its own family: an SD 1.5 embedding has no effect on SDXL, and SDXL embeddings (two tensors, `clip_l` and `clip_g`) need an SDXL model. The list marks embeddings for another family as *(other model family)*; if you use one anyway, the render skips it and the finished job in the queue says *Not applied*. Loaded embeddings stay loaded with the model, so switching between them costs nothing. An embedding whose name is an ordinary word for the tokenizer (`style.pt`) can't be told apart from that word: rename the file.

## Picking settings for a model

Modern models need very different settings. When you select a model that came from the catalog, a blue bar offers **Use these** (recommended size, steps, guidance). Rough guide:

| Family | Size | Steps | Guidance (CFG) |
|---|---|---|---|
| SD 1.5 | 512×512 | 25–30 | 6–8 |
| SDXL | 1024×1024 | 25–30 | 5–7 |
| SDXL-Turbo / Lightning / LCM LoRA | 512–1024 | 1–8 | 0–1.5 |
| SD 3.5 | 1024×1024 | 28–40 | 3.5–4.5 |
| FLUX.1 [dev], FLUX.2 [dev] | 1024×1024 | 28 | 3.5–4 (embedded guidance) |
| FLUX.1 [schnell], FLUX.2 [klein], Z-Image-Turbo, Krea 2 Turbo | 1024×1024 | 4–9 | 0–1 (distilled) |
| Qwen-Image | 1328×1328 | 40–50 | 4 |
| FLUX.3 Image [klein] | 1024×1024 | 16 | — (distilled) |
| FLUX.3 Image [klein] base | 1024×1024 | 50 | 3.5 |

Distilled models ignore negative prompts and CFG; that is expected.

**Sizes.** The size chips beside width and height include 512×768 for portraits. **★ Recommended for …** shows the sizes the selected model's family was trained for (in green; the ones already among the presets turn green too), and a note appears when the current size isn't one of them. Families come from the catalog, else from the checkpoint's name. The list is `config/resolutions.yaml`: add a family's sizes, point one family at another with `like:`, or add a name pattern under `match:`; reload the page to see a change (no restart needed).

### FLUX.3 Image [klein]

FLUX.3 Image Klein (Black Forest Labs, October 2026; a 5.6B transformer with a Qwen3-VL text encoder) comes as a *modular* diffusers checkpoint, with a `modular_model_index.json` instead of `model_index.json`. Download it from the catalog (search *flux 3*: *FLUX.3 Image [klein]*, step-distilled, 16 steps; or *… base* with CFG and negative prompts). The download skips the repo's single-file copies, its fp8/nvfp4 variants and the prompt upsampler (a separate download: see *Upsampling a prompt*); both are gated under the FLUX Kommunity License, so accept it on the model page and set `HF_TOKEN` first. A downloaded folder copied into `models/diffusers` by hand works too.

- Prompts render as you wrote them: FLUX.3's prompt upsampler (a separate model that rewrites the prompt into a long caption) is left out, so the same seed gives the same image.
- *Image-to-Image* gives FLUX.3 the input as a **reference** to edit or recompose ("make it night", "the same cat on a sofa"), not as a start image, so *Strength* has no effect; the image's settings record `image_as_reference`.
- Live preview, Stop, custom sigmas, LoRAs, *Tiling* (latent rolling), the XYZ grid and **Precision** work as for other models; scheduled CFG uses its first value.
- **The Explorer works with FLUX.3** (and its GGUFs), and the same way with **FLUX.2 [klein]**: branches, pictures, Zoom in and Auto fix, pans, zoom outs, Turn and Refocus. Since FLUX.3 reads an input image as a reference, its branches noise the model's estimate themselves, with each branch's seed, and run the rest of the render's own schedule (a branch at step 0 with the render's seed gives the render again). Word suggestions use ablation (it has no attention maps yet), so they need a vision model; mixing in a prompt doesn't work yet. Not yet: ConceptAttention.
- **Smaller GPUs: pick a Precision** (next to the model). The download is 20.3 GB: the transformer 11.1 GB, the Qwen3-VL-4B text encoder 8.9 GB, the VAE 0.3 GB. Black Forest Labs measured a peak of 31 GB at 1024×1024 with everything on the GPU, so full precision runs without offloading only on 32 GB cards; below that GRADIENT offloads (model offload on 24 GB, more on smaller cards), which is slower. A precision applies to the transformer; *Text encoders too* (`+text`) quantizes the text encoder as well. On 16 GB use 8-bit with text encoders (`bnb-8bit+text`, `torchao-int8+text`, `torchao-fp8+text`), about half the weights; on 8–12 GB 4-bit NF4 (`bnb-4bit+text`, CUDA), about 6 GB of weights. These are first figures, not measurements in GRADIENT. **GGUF files** of FLUX.3's transformer work too: community conversions of BFL's weights come at about 6 GB (Q8_0) to 3.4 GB (Q4); files with `_sd` in the name are step-distilled and go with *FLUX.3 Image [klein]*, the others with the base model (GRADIENT tells them apart by their tensor names, since they are tagged plain *flux*, and refuses a mismatch). Get one with **Get a GGUF…** under Precision (unsloth's conversions, one repo per variant, so the file fits the model you picked; about 3.3 GB at Q3 to 6.1 GB at Q8_0) or as described under *Using a GGUF file* (a link to the file; in repos where they sit in subfolders a repo id alone won't do), then pick it under Precision (`gguf:<file>`; with *Text encoders too* the text encoder gets torchao int8). *For GGUF* in the catalog downloads FLUX.3 without its 11 GB transformer (9.2 GB). GGUFs made by others stay under the FLUX Kommunity License; their cards say so. `performance.default_quantization` sets a precision for every render that doesn't choose one.

## Research controls

### Scheduled guidance (CFG)
The *Guidance* field (API: `guidance_scale`) accepts a number or a schedule, applied per step:

- `linear(9, 3)`: ramp from 9 on the first step to 3 on the last
- `cosine(9, 3)`: the same with a cosine ease
- `9@0, 5@15, 3@30`: keyframes `value@step`, linearly interpolated
- `[[0, 9], [15, 5]]`: keyframes as JSON (API)

Schedules apply to classic-CFG models (SD 1.5, SDXL, SD 3.5, PixArt, Kolors). On guidance-distilled models (FLUX, Z-Image) the first value is used and the image metadata records `guidance_schedule_applied: false`.

### Custom sigma schedules
*Custom Sigmas* (API: `custom_sigmas`) are passed to the scheduler's `set_timesteps(sigmas=...)` and override *Steps*. Use a scheduler that accepts sigmas: `EulerDiscreteScheduler` for UNet models (Karras-style values such as `14.6, 6.0, 2.0, 0.5, 0.0`, the last value is the final sigma), or the default `FlowMatchEulerDiscreteScheduler` for flow-matching models (values in (0, 1]).

### Sensitivity maps
`POST /api/v1/visualize/parameter-sensitivity` renders the same seed at *p − δ* and *p + δ* and returns a heatmap of where the image changes:

```json
{
  "base_request": {"model_id": "sdxl-turbo", "prompt": "a lighthouse at dusk", "width": 512, "height": 512,
                   "num_inference_steps": 4, "guidance_scale": 1.5, "seed": 1},
  "target_parameter": {"name": "guidance_scale", "delta": 0.25}
}
```

Use `"name": "lora_weight:0"` to measure the first LoRA's weight instead.

### Modulation lanes
A lane changes one thing for part of the denoising run. `start` and `end` are fractions of the steps; a lane is active on steps `floor(start·N)` to `ceil(end·N) − 1`. Early steps decide composition, late steps decide texture and detail, so the same change does very different things depending on when it runs. Lanes are a field of every generation request (`modulation`), so they also work in the API, scripts and XYZ grids; the Lab tab has an editor with a timeline.

| `type` | Fields | Effect while active |
|---|---|---|
| `prompt` | `prompt`, `mode` (`replace` or `blend`), `value` (blend weight, default 0.5) | Uses another prompt's text embeddings, or mixes them with the main prompt's |
| `guidance` | `value` | Sets the CFG scale (SD 1.5, SDXL, SD 3.5, PixArt, Kolors) |
| `attention_scale` | `targets` (glob over attention layer names), `value` | Multiplies the output of the matching attention layers; `0` switches them off |
| `lora_weight` | `lora_index`, `value` | Sets the weight of one of the request's `loras` |
| `prompt_injection` | `prompt`, `targets` (a pattern, or `sdxl-style` / `sdxl-layout`), `mode`, `value` | The matching cross-attention layers read this prompt instead of the main one (UNet models: SD 1.x/2.x, SDXL); `blend` mixes the two |

```json
"modulation": [
  {"type": "prompt", "start": 0.0, "end": 0.3, "prompt": "a castle on a hill"},
  {"type": "attention_scale", "start": 0.0, "end": 0.5, "targets": "up_blocks.*attn2", "value": 0.0},
  {"type": "guidance", "start": 0.7, "end": 1.0, "value": 2.0}
]
```

Notes:

- `GET /api/v1/lab/layers?model_id=...` lists a model's attention layers and suggests patterns (`*attn2` = all cross-attention in a UNet; DiT models use names like `transformer_blocks.12.attn`). Several patterns can be comma-separated.
- Guidance lanes can't switch CFG on or off mid-run, because the batch layout is fixed at the first step. Values stay above 1 if the run started with CFG, and at or below 1 if it didn't.
- Prompt lanes need embeddings of equal length. That is always true for CLIP/T5-padded families (SD 1.5, SDXL, SD 3.5, FLUX.1); for models with variable-length text encoders, keep the prompts a similar length. A blend that is active on the very first step takes effect from step 2 (the image metadata notes this).
- Prompt injection puts a prompt into chosen blocks only. In SDXL, InstantStyle found that `up_blocks.0.attentions.1` carries style (colour, material, atmosphere) and `down_blocks.2.attentions.1` the layout: `sdxl-style` injects a style without moving the composition or adding the style's objects. In other UNets the presets find the block in the same place by the model's structure (the first up block with cross-attention, the deepest down block with it): in SD 1.5, whose first up block has no attention, `sdxl-style` targets `up_blocks.1.attentions.1`, and the run's notes say so. InstantStyle measured the roles in SDXL only. Only the conditional half of CFG changes; the negative prompt stays. The *Style into SDXL style blocks* preset and the styles' *Style blocks only* position use it.
- The image metadata records which lane types were applied (`modulation_applied`) and how many layers each pattern matched (`modulation_layers`, `prompt_injection_layers`), and for prompt injection in how many steps it ran (`prompt_injection_steps`).

### Gated feature models (DINOv3)

Token ablation measures changes with DINOv3 ViT-S/16 when it is available, and falls back to the ungated DINOv2 small (and says so). DINOv3 is gated by Meta. To use it:
1. Sign in on Hugging Face, open [facebook/dinov3-vits16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) and submit the access form (Meta reviews requests, so approval can take a while or be declined).
2. Create a *read* token at huggingface.co → Settings → Access Tokens.
3. Give GRADIENT the token: run `hf auth login` in GRADIENT's environment, or set `HF_TOKEN` before starting it, or paste it in the Models tab for the session.
4. Download **DINOv3 ViT-S/16** in the Models tab (Lab measurements use the local copy).

### Reproducibility
Every image is saved under `experiments/<run id>/` with its full parameters in the PNG text chunk `grad_parameters` (including the resolved seed, scheduler, pipeline class, dtype and memory mode), and logged to `data/database/gradient_data.db`. Databases from earlier versions are upgraded automatically on start (new columns are added and filled from the stored parameters). Image *i* of a batch uses seed `seed + i` and regenerates identically on its own.

## Lab

The **Lab** tab shares one set of base settings (model, prompt, size, steps, guidance, seed) between its tools. Keep a fixed seed so the tools look at the same image. Progress and the current sampler step are shown under the settings.

**Saving Lab images.** Hover over a Lab image and click **↓ Save**: the file name says what it is (`gradient_taylor_sensitivity_seed1234_cfg7_sd15.png`: tool, map, word or step, seed, CFG, model). Every Lab PNG, saved this way, with right-click or from the gallery run's `maps/` folder, carries the settings of the render it belongs to and which tool and map it is, with a note on how to read it. **Drop it on GRADIENT** later and *Open in <tool>* brings back those settings.

### Explorer

The Explorer travels through the model one region at a time. Open it from the Lab (*Explore the Lab settings*), from any image (right-click → **Explore…**), or beside the render forms (preview panel → **Explore**, a compact version; *Open in Lab* continues there with the full tools). Any picture can be explored too, rendered here or not: **Explore a picture…** in the Lab, or drop it on the app → **Explore this picture** (see *Exploring a picture* below). Every image the Explorer shows can be saved: **↓ Save this image** under the current image, *↓ Save* on each branch and in the viewer (PNG; renders carry their settings).

1. **Mark a region** on the image (rectangle, brush, eraser). Nothing marked = the whole image. The strip below shows what the model predicted at each step (*How it formed*); the percentage is how much that prediction still changes before the end.
2. **Where can it move?** (*Measure*) branches the region with new noise at several steps and measures how much it changes, in DINO features (or pixels without a vision model). The curve is 1 at step 0 (a completely new region) and falls to 0 where the region has settled; the grey band marks where it settles. *Big changes*, *Variations* and *Details* pick the steps where about 75 %, 45 % and 15 % of the change is left. The dashed line is a **free estimate** from the render alone (how far the prediction still was from the final image at that step); the summary says how far it is off and how well its map matches the measured one, so you can judge whether to trust it for a model.
3. **What drives it?** (*Suggest words*) ranks the prompt's words by how much they act in the region: attention maps on SD 1.x/SDXL (cross-attention) and FLUX/SD 3.5 (ConceptAttention) with one render, or ablation (one render per word) for any model. *× here* is how concentrated a word is in the region (1 = spread evenly). Each word gets alternatives from the text encoder's vocabulary; type your own, or *ask the LLM* if one is installed.
4. **Branch** from the chosen step: *New noise* makes variations; picked words make word branches (all with the same noise, so only the word differs); *Mix in a prompt* blends the prompt's embeddings with another prompt's (like conditioning *average*); with a LoRA, *LoRA weights to try* branches its weight. **Keep the region's structure** keeps the region's coarse shapes and gives the branches new detail only: after every step the branch's low frequencies (blocks of about 128, 64, 32 or 16 pixels) are set back to the parent's, so the layout stays and the finer detail is the model's. Use it to fix details (a face, eyes, hands, text), to deblur (a blurry region gets sharp detail in the same shapes), or for variations that keep the composition. The **Presets** set it up: *Fix detail* keeps forms (about 32 px) and branches from 45 % of the run; *Deblur* keeps everything coarser than about 16 px and branches from 30 %, so the fine detail is all new. Each branch shows *detail ×1.4*: its fine detail in the region compared with the image (above 1 sharper). Only the region changes; everything outside it is copied from the original after every step, so it stays exactly the same (a soft edge of about 16 pixels blends the border).
5. **Compare the branches**: after rendering, the branch viewer opens. **← →** step through the image and its branches (↑ ↓ too, Home = the image), **hold Space** to flip to the reference, **W** a wipe between the two, **D** their difference (bright = changed), **M** the region's outline. The reference is *This image* until you pin the shown branch with **R** (**O** goes back to the original), so you can also compare branches with each other. **Enter** continues from the shown branch, **Esc** closes the viewer and shows the grid. Keys are ignored while you type in a field.
6. **Continue from here** makes a branch the new image; the path above the image lets you go back to any point. Branches are saved to the gallery with their path, so *Explore…* on a saved branch continues where you left off. *Use as input* sends a branch to image-to-image.

**Exploring a picture.** A picture explored as it is (a photo, a drawing, another app's render, an image-to-image render) has no run to replay, so the Explorer makes one from it: it encodes the picture and noises it to each step's noise level with one fixed noise, a path that ends exactly at the picture. Branches start from that path like any other, so they get the model's detail at the chosen step, and **every pixel outside the region stays exactly the picture's** (the region's soft edge, about 16 pixels, lies inside it). The picture's settings come along and also fill the Lab's settings: a GRADIENT image's all of them, another app's (A1111/Forge, ComfyUI, InvokeAI) its prompt, negative prompt, steps, CFG, seed and sampler with the Lab's model (model names differ between apps); without settings, the Lab's. Describe the picture in the prompt, since the model sees it for the new parts, or press **✨ Describe** beside it (see *Describing a picture*). The size follows the picture (its longer side at most the Lab's width or height). The strip of predictions and the settle-time map are hidden for a picture (they would only show the picture); use *Where can it move?* to find the step. *Explore…* on a gallery image whose run can't be replayed (an image-to-image render, a branch of a picture, an image without settings) explores it as a picture.

**Zoom in** (*4 · Zoom in*). A small detail has little room in the latent (an eye 24 px wide in a 1024 px image is 3 latent pixels), so no step fixes it at that scale. **Zoom into the region** crops the region with a margin (small, medium or large), upscales it so its longer side is the model's size (at most ×4) and explores that crop as a picture, with the region already marked. Branch it (*Fix detail*), compare the branches, and **Paste back** the best one (in the grid or the viewer): it is downscaled into its place, its broad colour and brightness shift is removed (the new detail stays), and only the region changes, feathered inside it. The result is saved to the gallery and becomes the explored picture, with the same region marked, so you can try again or fix the next detail. **Back without pasting** returns to the image as it was. Zooms nest: zoom further inside a zoom, paste back one level at a time.

**Drawn by: inpainting and edit models** (*3 · Branch*). By default branches come from this model's own path. **Drawn by** hands the marked region to another installed model instead, and *Render branches* becomes **Redraw**:
- an **inpainting model** (*FLUX.1 Fill [dev]*, *SDXL Inpainting*, *SD 1.5 Inpainting* in Models → Diffusers) is trained to fill a masked area: the best choice for the new part of a **pan or zoom out** (set *New: all*) and for fixes (*keep the look*);
- **any other model inpaints with its own weights** (diffusers derives the inpaint pipeline, no extra memory): SD 1.x, SDXL, SD 3.x, FLUX.1, FLUX.2 [klein], Qwen-Image, Z-Image, Chroma;
- an **edit model** (*FLUX.1 Kontext [dev]*, *Qwen-Image-Edit-2511*, FLUX.2) follows an **instruction** (*extend the meadow to the right*, *sharpen the eyes*; empty: natural detail, keep the rest). Kontext can redraw just the region or, like the others, the whole picture, of which only the region is kept.

The prompt for the region is the picture's (a pan's surroundings prompt included) unless you type one. *Steps* and *Size* (the longer side it draws at; the result is fitted back) default to the model's. The candidates are branches like any other: seam, detail, ★ best, the viewer, **Paste back** inside a zoom. **Continue from here** opens a redrawn branch as the picture (it has no path through this model); zooms and the panorama stay. Every pixel outside the region is kept exactly. **Auto fix** uses the *Drawn by* model too, with 60 % new so each region keeps its look.

**Turn** (in *5 · Pan, zoom out, turn*) rotates the view a few degrees (2°, 4°, 8°) around the focal plane, by depth: each pixel moves by its nearness (nearer than the focus against the turn, farther with it; the nearest wins where they meet). What was hidden, and the border the view turns to, is pre-filled and marked like a pan's new part: branch it, or let an inpainting model draw it (*Drawn by*). The depth is a depth model's, or the height map of a PBR set opened with *Explore it*; it moves with the view, so turns add up. Keep the angles small: the hidden parts grow with them.

**Find and Auto fix** (also in *4 · Zoom in*). **Find** asks a detector where the faces, eyes, hands or text are (pick the chips, or name anything: *a cat, a logo*). It needs a detector from Models → Vision: **OWLv2 Base** (the tested one) or **Grounding DINO Tiny**; `lab.detector_model` picks one when both are installed. Found regions are listed with a score; click one to mark it, untick the ones to leave alone. **Auto fix** then does for each what you would do by hand: zoom in, branch 2–8 candidates from 45 % of the run with the forms kept, and paste back the best. The best has the most new fine detail (up to ×3), the look kept (little change after a blur), and no visible seam; the report lists the winner per region with those three numbers. The fixed image becomes the explored picture, so you can branch it further or go Back. With nothing found, Auto fix takes the marked region. When you branch by hand, the branch Auto fix would choose shows **★ best**.

**Upscale by tiles** enlarges the whole image (×2, ×3 or ×4), then redraws it tile by tile at the model's size (the session's width and height), each tile keeping its coarse structure (the *Keep the region's structure* setting, or forms when it is off) and the pixels its finished neighbours already drew in the overlap. *New detail* (subtle, medium, strong) picks the step the tiles branch from (70, 55 or 40 % of the run). The result is saved to the gallery; *Explore it* continues on it at its own size. The prompt applies to every tile: keep it about the picture's content and texture rather than its layout.

**Pan and zoom out** (*5 · Pan and zoom out*). **← ↑ ↓ →** move the view by 1/8, 1/4 or 1/2 (in whole latent pixels); **Zoom out** ×1.25, ×1.5 or ×2 shrinks the image into the middle of the same frame. The new view becomes the explored picture: the kept part stays exactly, and the new part plus a 16 px ring of the kept part along the seam are marked as the region. The new part is pre-filled with a smooth continuation of the kept part (its nearby colours and light, spreading outwards). **Start** sets where branches begin: *anchored* (the default: from 25 % of the run, the broad layout of the pre-fill kept) lets the kept part and the pre-fill set the composition, so the model continues the picture; *close* (from 45 %, shapes kept) changes less; *free* starts from noise, where the model composes the whole region by itself, so it may draw a second subject around the kept one. Render branches, compare, and **Continue from here** on the best one; each branch shows its **seam**: the edges along the region's border compared with the edges beside it, about 1 when the border can't be seen, above 1.5 (amber) a visible seam. **Prompt for the new part**: a portrait's own prompt asks for another face, so by default the new view gets a prompt for *the surroundings* (the background and environment continuing naturally, in the same light, colours and style) and its negative prompt gains *duplicate, second person, extra head, extra face, frame, border, text, watermark*. It works without setup. *A vision model describes the surroundings* asks ✨ Describe's model what lies around the subject (setting, background, how the clothing continues, light, style; not the face) and uses that; if no vision model answers, the surroundings prompt is used and the Explorer says so. *Keep the picture's prompt* is the old way. Either way the prompt is shown above the image and can be edited (changing it starts again from the view). Pans build a **panorama**: each view is placed where the camera was, and *Save the panorama* downloads it with the current view. Zooming out again and again makes an "infinite zoom" sequence (each step is saved to the gallery when you branch). Dedicated inpainting models (SDXL Inpainting, FLUX.1 Fill) harmonise edges better than the region lock; they are not used yet.

**Refocus** (*6 · Refocus*). Moves the focus, as with a lens: **Refocus on the marked region** estimates depth with an installed depth model, takes the region's depth as the focal plane, and blurs every depth layer by its distance from that plane (*Aperture* sets the largest blur, *Depth of field* how much depth around the focus stays sharp). The layers are blurred and stacked from far to near, so a blurred foreground spreads softly over the background without dark halos. Without a depth model (or with *Depth model* off) the marked region itself is the near plane and everything else is blurred. Depth models come from the Models tab → Vision and are never downloaded on their own: **Depth Anything 3** *Mono Large* (0.35B, made for single pictures, with a sky score: the sky counts as farthest), *Small* (0.08B) or *Base* (0.12B), or **Depth Anything V2 Small** (25M). All four are Apache-2.0; DA3 Large, Giant and the nested models are non-commercial and not listed. DA3 runs with its official network code, vendored in `src/gradient/vendor/depth_anything_3` (the same subset as the TextureMapGen package). With several installed, pick one next to *Depth model*; `lab.depth_model` sets the default. The result is saved and becomes the explored picture. A photo holds no light from behind objects or detail that was never in focus, so the model draws them: **Mark: newly in focus** marks what is now in the focal plane but was soft in the picture (with the *Deblur* preset), and **Mark: revealed background** marks the zones behind blurred foreground edges (structure kept at about 64 px, from 35 % of the run). Monocular depth is weakest on hair and thin structures, where halos show first; the revealed-background branch is the fix. The depth map is shown beside the buttons (white = near).

**Guidance in the region / outside** (under *Branch*) is the other kind of refocus, emphasis without blur: a stronger CFG inside the region makes it sharper and closer to the prompt, a weaker one outside lets the rest relax. Leave a field empty to keep the render's guidance there. It works with any model that makes an unconditional prediction: those that batch CFG (SD 1.x, SDXL, SD 3.x) and those that run it as a second pass (FLUX.3 and FLUX.2 [klein] base, Qwen-Image with a negative prompt, FLUX.1 with true CFG). Guidance-distilled models (FLUX.1 dev, FLUX.2 and FLUX.3 [klein]) have no CFG to vary; the branches then say that spatial guidance did nothing.

How it works: a branch takes the model's denoised estimate at that step, noises it back to the step's noise level (with new noise, or under another prompt) and denoises only the remaining steps through the model's own image-to-image pipeline, so late branches are cheap. The explorer needs a σ-based sampler (Euler, Euler a, DPM++ 2M, UniPC, DEIS, LMS, flow-matching Euler); others (DDIM, PNDM, Heun) are replaced by Euler, with a note. Image-to-image renders can be explored from the Image-to-Image preview (it has the input image), or as pictures. Custom sigmas and modulation lanes are not used by the explorer yet. `lab.explore_batch` (default 4) sets how many branches render together; lower it if a large model runs out of memory.

### Taylor preview
Computes the derivative of the whole image with respect to the guidance scale, ∂image/∂w. The browser then previews any nearby CFG value instantly as image(w + Δ) ≈ image(w) + Δ·∂image/∂w, while you drag the slider.

- **Exact JVP** (SD 1.x/SDXL): one forward-mode autodiff pass through every sampling step, the text-conditioned UNet and the VAE. It costs about as much as 2–3 normal renders and needs CFG above 1. Attention runs in plain math mode during this pass, so it uses more VRAM than a normal render.
- **Finite differences** (any family): renders at w − δ, w and w + δ (δ = 0.5 by default).
- **Auto** uses the exact JVP where it can. If the JVP fails for a model (some custom checkpoints, offloading setups), it uses finite differences instead and says why under the result; the server log has the details.
- **Render exact at this CFG** renders the real image and reports how much of the change the prediction captured. The prediction is first-order: good for small Δ, it drifts once the composition starts to change.
- **Sensitivity map** shows |∂image/∂w| per pixel (mean over RGB): where the guidance scale matters. Typically edges and high-contrast detail are brightest (more guidance sharpens and darkens lines), then lit planes (contrast and saturation shift), then fine texture; dark areas stay the same. The colours are stretched between the map's own 1st and 99.5th percentiles, so they compare places within one map, not two maps; the mean in the header is the absolute amount. It holds for small changes of CFG: check with *Render exact at this CFG*.
- **↓ Save this prediction** saves the slider's preview at the chosen CFG (marked as a prediction, not a render); **↓ Save the signed tangent** saves ∂image/∂w with its sign (128 = no change).

API: `POST /api/v1/lab/taylor-preview` with `{"base_request": {...}, "method": "auto" | "jvp" | "finite_difference", "delta": 0.5}`. The tangent comes back as an 8-bit PNG: value = 128 + 127·t / `tangent_scale`, with t in image units (0–1) per unit of CFG.

### Maps

Where and how much the image depends on a setting, on the noise and on the prompt, for the Lab's base settings. Every map can be saved (hover → *↓ Save*) and carries its settings and a note on how to read it.

- **Formation** renders once and records each step: for every place, the step after which the model's predicted final image stops changing there (dark: settled early; bright: still changing late), and the share of the image settled after each step. Layout usually settles first, then shapes, then texture. The scale is the share of the run, so two models or samplers compare directly. The Explorer shows the same map under *When each place settled*.
- **Sensitivity sweep** renders one setting at several values with the same seed: **CFG**, **Steps**, **LoRA weight** (the LoRA picked in the base settings) or **Word weight** (a word of the prompt, as `(word:w)`). Between neighbouring values it measures how much the image changed per unit (pixels; with a vision model also DINO, structure and content) and where (maps on one colour scale for the whole sweep). The chart marks **jumps** (at least twice the sweep's median): where the composition flips. Calm stretches are settings that don't matter much there. Use it to find the useful range of an unknown model's CFG and steps, or where a LoRA kicks in, where it works and where it breaks. The renders are saved to the gallery with their settings.
- **Seed variance** renders new seeds and shows the per-pixel spread: bright places are left to chance, dark ones are fixed by the prompt and settings; *Average image* is the mean of the renders. **Uncertainty from a step** keeps the first part of the run (e.g. 25 %, 50 %, 75 %) and branches with new noise from there: how much is still undecided at that point, over the whole image.
- **Guidance** renders once with CFG above 1 and records, at every step, the difference between the conditional and the unconditional prediction, weighted by its effect on the predicted image (σ · w): where the prompt pulls the image away from the unconditional one, and when (early, middle and late maps on one scale, and the push per step). Guidance-distilled models (FLUX.1 dev, distilled FLUX.2/3, Turbo models) make no unconditional prediction, so there is nothing to map.

### Attention maps
Shows where each word or concept is in the image. The tool picks the method from the model family; the switch above it overrides that.

**ConceptAttention** (FLUX.1, FLUX.2, SD 3.5; Helbling et al., ICML 2025) works on multi-modal DiTs, where text and image share one attention:

- Each concept word becomes an extra token that runs through the double-stream blocks with the text stream's own weights. Concepts attend to the image and to each other; the image and prompt never attend to the concepts, so the image is bit-identical to a normal render. The extra cost is a few tokens per block.
- The map for a block is the softmax over concepts of the dot product between image and concept attention outputs, averaged over the chosen blocks and steps. In every patch the probabilities add up to 1, so all maps share one scale, and the segmentation view colours each patch by its strongest concept.
- Concepts don't have to occur in the prompt. List the things you expect plus "background", since a concept that is absent still takes probability where nothing else fits. Single words work best: each concept is one token (the word's first T5 token on FLUX.1, its last token on SD 3.5's CLIP and on FLUX.2's Qwen3/Mistral encoder).
- *Blocks* takes indices such as `9-18`, `12,15,18` or `all`; the default is the deeper half, as in the paper's experiments (FLUX.1 has 19 double-stream blocks, FLUX.2 [dev] 8). Deeper blocks localize better than early ones, and the paper found averaging all blocks best for segmentation, so `all` is worth a try. *Count blocks* shows the number for the selected model.
- Only the double-stream blocks are used; FLUX's single-stream blocks are not. Other families (Qwen-Image, Z-Image, Chroma) are not supported yet; token ablation works for every model.

**Cross-attention** (SD 1.x/SDXL) shows where each word of the prompt is attended to, averaged over the chosen cross-attention layers and steps. Only the selected layers compute explicit attention probabilities, and only on the selected steps; everything else keeps the fast attention kernels, and the image matches a normal render up to rounding. The bar under each word compares how much attention it receives; each map is normalized on its own.

For both, use an early step range (0–30%) to see layout and a late one for detail.

API: `POST /api/v1/lab/concept-attention` with `{"base_request": {...}, "concepts": ["lighthouse", "sea", "sky", "background"], "blocks": null, "start": 0.0, "end": 1.0}`, and `POST /api/v1/lab/attention-maps` with `{"base_request": {...}, "words": ["lighthouse"], "layers": "*attn2", "start": 0.0, "end": 1.0}`.

### Token ablation
Removes one word at a time, re-renders with the same seed and measures how far the image moved in the feature space of a vision encoder. Unlike attention maps it measures the causal effect of the word, and it works for every model family. It costs one render per word, plus one.

- **Remove word**: drops the word from the prompt (any model). Later words shift position, which is part of the effect.
- **Mask embedding** (SD 1.x/SDXL): keeps every other token in place and replaces only the word's token embeddings with those of the empty prompt.
- Results are ranked by mean per-patch feature distance (1 − cosine similarity); *global* is the distance of the image-level (CLS) feature. The map shows where the image changed.
- The default encoder is **DINOv3 ViT-S/16**, which is gated: accept Meta's licence on Hugging Face, then download it under *Models → Vision*. Without it GRADIENT falls back to **DINOv2-small** (Apache-2.0) and says so. Set `lab.feature_model` in `config/config.yaml` to change the default.

API: `POST /api/v1/lab/token-ablation` with `{"base_request": {...}, "mode": "remove_word", "words": null, "max_words": 12, "feature_model": null}`.

### Style check
Which styles change the image, and does your subject survive them? Pick up to 16 styles, one or more positions (template, before, after, own chunk) and optionally later starts (`0, 0.3`). The Lab's settings render without a style and with each variant, on the same seeds (up to 4), and each variant gets:

- **Strength**: the DINO distance from the unstyled image of the same seed, on a scale where 1 means the style changes the image as much as a new seed would.
- **Content kept**: how well a CLIP or SigLIP model still finds your (unstyled) prompt in the image, relative to the unstyled images: 1 = as well as without the style, 0.8 = the style pushed part of the subject out. It needs a CLIP model (*CLIP ViT-B/32* in the Models tab, vision).
- **Consistency**: how alike the style's images are across seeds. A style with a strong signature makes them more alike than the unstyled ones (shown under the table).
- **Tokens** of the styled prompt and notes: a missing style, LoRA tags not found, a prompt cut at 75 tokens.

The scatter puts strength against content kept: the useful styles sit right (strong) and high (subject kept); dashed lines mark a new seed's change and the unstyled content. Click a dot or a row to see its images next to the unstyled ones. Every image, the contact sheet and the report are saved as a gallery run (*Lab · style check*), so a run on your styles file can be compared later. To see which words of a style do the work, run Token ablation on the styled prompt (*Apply to prompt* in Text-to-Image, then *Send to Lab*).

API: `POST /api/v1/lab/style-check` with `{"base_request": {...}, "styles": [...], "positions": ["template"], "style_starts": [0], "num_seeds": 2, "feature_model": null, "clip_model": null}`.

## Memory modes

`performance.memory_mode` in `config/config.yaml` (or `GRADIENT_MEMORY_MODE`):

| Mode | VRAM | Speed |
|---|---|---|
| `gpu` | whole model on the GPU | fastest |
| `balanced` | components moved to the GPU when used (model CPU offload) | small slowdown |
| `low` | layer groups streamed to the GPU with CUDA streams (group offload) | slower, very low VRAM |
| `minimal` | sequential CPU offload | slowest |
| `auto` (default) | chosen from model size and free VRAM | |

Large models (FLUX, Qwen-Image) need plenty of **system RAM** when offloaded (roughly the model's download size). `performance.max_cached_pipelines` (default 1) controls how many models stay loaded: loading another model unloads the previous one first, its offloaded weights in RAM included.

**Freeing VRAM.** The **Memory** button in the header shows the VRAM in use and what is loaded: image models, the vision models used for metrics (DINO, CLIP or SigLIP: the Lab's measurements, ArtAgents' scoring through `/lab/embed`) and LLMs, each with its size. **Free VRAM** unloads all of them; *Unload* next to a kind frees only that one, and *Clear caches* drops the Explorer's paths and other caches (memory, not VRAM). A running job finishes first. Models load again when a render or the Lab needs them, so the only cost is the next load. From a script: `POST /api/v1/system/unload` (all) or with `{"targets": ["vision"]}`.

## Upsampling a prompt

**✨ Upsample** beside Text-to-Image's prompt rewrites a short request as a detailed prompt: medium, style, scene, lighting, camera, each subject's colours, materials and position, quoted text kept word for word. *↶ Short prompt* brings yours back. It uses **FLUX.3's prompt upsampler** (Black Forest Labs, a Qwen3.5-9B fine-tune, Apache-2.0, 18.8 GB): download it from the catalog (Models → Vision, *FLUX.3 prompt upsampler*). Its prompts are written for FLUX.3 [klein]; other models can use them, but CLIP-based ones (SD 1.5, SDXL) read only the first 75 tokens. On a 16 GB GPU it loads 8-bit when bitsandbytes is installed (`install --with-quant`), else spreads to the CPU (slower); on two GPUs it spreads over both; it is unloaded with the vision models (Memory). It can also run in Ollama or LM Studio (a GGUF of it, e.g. unsloth's): set `upsample.backend` to `ollama` or `openai` and `upsample.ollama_model` / `openai_model`. Any model can be given its system prompt the same way, which the experiment below compares. Text-to-image mode only for now (its edit and bounding-box modes need reference images). API: `POST /api/v1/prompts/upsample`.

## Describing a picture

**✨ Describe** has a vision model write a prompt for a picture GRADIENT didn't make: beside the prompt of a picture in the Explorer, beside Image-to-Image's prompt (*Describe the input*), and in the dialog of a dropped image without a prompt (the description then goes with *Use as input image* and *Explore this picture*; edit it there first). The ⚙ beside the button picks the model and what it writes: a prompt in sentences (default), tags for booru-tagged models, or a detailed description.

Three kinds of vision models, as in ArtAgents:

- **Ollama** (`describe.ollama_url`, default `http://127.0.0.1:11434`): any installed model with the *vision* capability, e.g. `ollama pull gemma4` or `qwen2.5vl`.
- **An OpenAI-compatible server** (`describe.openai_url`, default `http://127.0.0.1:1234/v1` for LM Studio; llama.cpp's server is on 8080, vLLM on 8000; `describe.openai_api_key` if it needs one): the model loaded there (JoyCaption, Qwen2.5-VL, Gemma...).
- **Local**, inside GRADIENT: a vision-language model in `models/vision`, e.g. **SmolVLM2 2.2B Instruct** or **SmolVLM2 500M** from the Models tab (Apache-2.0; run with transformers, on the GPU queue like a render).

*Automatic* uses `describe.backend` (default `ollama`) and its `describe.<backend>_model`, else the first vision model found there. The ⚙ list shows what each one offers and which servers didn't answer. The image is sent at most 1024 px on its longer side.

## Your session is kept

GRADIENT keeps where you were: the open tab and gallery view, both render forms, the Lab's settings and tool, the Explorer's place (the picture or render, its path, the marked region, the step, zooms and the panorama), the preview panel's view (Result, Compare, Explore, Tile, Maps), the Maps pane's settings and lights, the Maps tool, the XYZ grid, the LLM chat, the Models tab's filter and the Describe choice. It is saved in the data folder (`data/ui_state.json`) a moment after each change and restored when GRADIENT opens, after a reload, a restart or in another browser. A tab in the address (`#lab`) wins over the saved one. The Explorer comes back with **Resume**: a picture loads at once; a render is rendered again when you press it (results and branches are in the gallery). To start fresh, delete `data/ui_state.json` (or `DELETE /api/v1/ui/state`) while GRADIENT is closed.

## Troubleshooting

- **"... is a gated model"**: accept the licence on the model's Hugging Face page, then give GRADIENT a token: paste it in the Models tab (*Save token* keeps it), set `HF_TOKEN`, or run `.venv/bin/hf auth login`. If a token is already set, **Check access** in the Models tab says whose it is and whether it can read the repo: the licence must be accepted with that account (not *pending*), and a fine-grained token needs *Read access to contents of all public gated repos you can access*.
- **Several Hugging Face accounts**: a licence counts only for the account that accepted it, and a token belongs to one account. The Models tab shows the account of the token in use (*Token of …*), and a gated download that fails names it. Either accept the licence signed in as that account, or paste and save a token of the account that accepted it (it replaces the `hf auth login` token).
- **"... was downloaded For GGUF"**: the model has no denoiser weights; choose a GGUF under Precision, or *Get a GGUF…* there.
- **Models on another drive, or in ComfyUI / A1111 folders**: Models tab → *Model folders* → add the folder (for ComfyUI or A1111, their `models` folder). GRADIENT reads them in their own layout, sub-folders included, and never deletes their files; choose which GRADIENT folder downloads go to.
- **Drive C: getting full**: add a GRADIENT folder on another drive (*Model folders*), make it the download folder, and **Move…** installed models there (Models tab → *Installed*): on the same drive it is a rename, across drives a copy (with progress, cancellable: the model stays where it was) and then the original is deleted. Loaded image models are unloaded first. Models in ComfyUI / A1111 folders are moved in those apps.
- **Out of memory (HTTP 507)**: lower the resolution or batch size, or set `memory_mode: low`.
- **PyTorch doesn't see the GPU**: run `.venv/bin/gradient info`. PyTorch 2.15 needs an NVIDIA driver with CUDA 13 support (R580+); with older drivers the installer falls back to PyTorch 2.14 + CUDA 12.6.
- **Model not in the list**: check it is in the right sub-folder (`diffusers/` needs `model_index.json`; single files go to `checkpoints/`). Hidden folders (starting with `.`) are ignored.
- **Stopping GRADIENT**: press **Ctrl+C** once in its window, click **⏻ Stop** in the web UI's header, or run `gradient stop` (`.venv\Scripts\gradient stop` on Windows) in another terminal. A running job stops at its next step (it shows as *stopped*, and *Retry* runs it again); waiting jobs stay in the queue for the next start. Press Ctrl+C a second time to stop at once, without waiting. On Windows, closing the console window also stops it cleanly.
- **Using GRADIENT from another computer**: set an API token first (`app.api_token` in `config/user_settings.yaml`, or `GRADIENT_API_TOKEN`), then listen on your network (`app.host: 0.0.0.0` or `gradient serve --host 0.0.0.0`). Other computers need the token: apps send it as `Authorization: Bearer <token>` (ArtAgents: `ARTAGENTS_GRADIENT_TOKEN` or the token field in the LoRA Lab), and a browser opens `http://<this computer>:8000/?token=<token>` once. This computer never needs it. Without a token, GRADIENT warns at startup when it listens beyond this computer.
- **Auto-reload**: `GRADIENT_APP_RELOAD=true` (for development; VS Code's Python extension loads a `.env` file into its terminals, so it can be on there without you noticing) runs the server in a second process that restarts when code changes. The console shows *Started reloader process*. Stopping works the same way in this mode.
- **Ctrl+C does nothing (e.g. in a VS Code terminal)**: if text is selected in VS Code's terminal, Ctrl+C copies it instead: click into the terminal to clear the selection and press it again. Some launchers start programs with Ctrl+C switched off; GRADIENT switches it back on at startup on Windows. If it still doesn't react, use **⏻ Stop** in the web UI or `gradient stop`. Open pages show *GRADIENT was stopped* (or *No connection to GRADIENT* if it closed or crashed), reconnect by themselves when it runs again, and offer a reload when it comes back as a new version. On Windows, `cmd` may still ask *Terminate batch job (Y/N)?* after GRADIENT stopped: either answer closes it.
- **Console at startup**: GRADIENT prints its version, the device it found (a *CPU only* line means PyTorch doesn't see a GPU) and the torch/diffusers versions. *The installed packages are from …* means the code is newer than the last install (e.g. after `git am` or `git pull`): run `update.ps1`/`./update.sh` or the installer, so new dependencies and the web UI are installed. The web UI shows the same note. Diffusers' own loading notices that say nothing (the empty float32 list, the safety-checker reminder, progress bars) are switched off; a one-time *Fetching N files* when a model's configuration is first downloaded is normal.
- **LLM chat disabled**: install the extra with `./install.sh --with-llm` (needs a C++ compiler), then download a GGUF from the Models tab (LLM filter).
