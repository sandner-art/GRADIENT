# GRADIENT API Documentation

This document provides an overview of the GRADIENT backend API. For detailed, interactive documentation, please refer to the automatically generated **Swagger UI** available at the `/docs` endpoint (e.g., `http://localhost:8000/docs`) or the **ReDoc** interface at `/redoc` when the backend server is running.

## Base URL

All API endpoints described here are relative to the base URL `/api/v1`.

## Authentication

None by default: GRADIENT listens on `127.0.0.1`. To use it from other computers, set an API token (`app.api_token` in `config/user_settings.yaml`, or `GRADIENT_API_TOKEN`) before listening on another address. Clients on other computers then send `Authorization: Bearer <token>` (HTTP and WebSocket); a browser opens GRADIENT once as `http://<address>:8000/?token=<token>`, which sets an HttpOnly cookie and drops the token from the address. Without it they get `401`. Requests from this computer never need the token, unless they came through a proxy (`X-Forwarded-For`, `Forwarded` or `X-Real-IP`): put a reverse proxy in front only together with the token. The console warns when GRADIENT listens beyond this computer without a token.

## Common Conventions

*   **Request Body:** `POST` and `PUT` requests typically expect a JSON request body conforming to the Pydantic models defined for the endpoint.
*   **Response Body:** Successful responses (`2xx`) usually return a JSON body. Error responses (`4xx`, `5xx`) return a JSON object typically containing a `detail` field with an error message or validation details.
*   **Identifiers:** Models (diffusion, LLM, LoRA, etc.) are primarily identified by strings which can be:
    *   Hugging Face Hub IDs (e.g., `runwayml/stable-diffusion-v1-5`).
    *   Local filenames relative to configured subdirectories (e.g., `my_model.safetensors` located in `data/models/checkpoints/`).
    *   Absolute paths on the server's filesystem (use with caution, less portable). The backend attempts to resolve these first if they exist.
*   **Image Format:** When images are required as input (e.g., Img2Img), they are expected as base64 encoded strings within the JSON payload. Output images are returned as base64 encoded strings within the JSON response.

## API Endpoints

Endpoints are grouped by functionality.

### Status (`/status`)

*   **`GET /status`**
    *   **Description:** Checks the basic operational status of the API.
    *   **Response:** `StatusResponse` JSON object containing `status` (e.g., "OK"), `timestamp`, and `version`.

### Generation (`/generate`)

Handles image generation tasks using diffusion models. These endpoints wait for the result, but the work still goes through the render queue (it shows in the Queue panel and can be stopped there; a stopped request returns `409`). To queue work without waiting, use `POST /queue`.

*   **`POST /generate/text-to-image`**
    *   **Description:** Generates image(s) from a text prompt and parameters.
    *   **Request Body:** `Text2ImageRequest`
        *   Includes `model_id`, `prompt`, `negative_prompt`, `height`, `width`, `num_inference_steps`, `guidance_scale`, `seed`, `scheduler_id`, `num_outputs`, `custom_sigmas`, `loras`, and optional `modulation` lanes (see the [user guide](user_guide.md#modulation-lanes); lane types `prompt`, `guidance`, `attention_scale`, `lora_weight`, `prompt_injection`).
    *   **Response (Success - 200):** `Text2ImageResponse`
        *   Contains a list of generated `images` (each with `image_base64`, `seed`, `parameters` and `output_id`, the image's id in the gallery; the PNG carries the same settings as the saved file), echoed `request_params`, `performance_ms` and `run_uuid`.
    *   **Response (Error):** `409` (stopped from the queue), `422` (Validation Error), `500` (Internal Server Error), `507` (Insufficient Memory).

*   **`POST /generate/image-to-image`**
    *   **Description:** Generates image variations based on an initial image and a text prompt.
    *   **Request Body:** `ImageToImageRequest`
        *   Includes all `Text2ImageRequest` fields plus `image_base64` (initial image) and `strength`.
    *   **Response (Success - 200):** `ImageToImageResponse`
        *   Contains `images`, `request_params`, `performance_ms`.
    *   **Response (Error):** `422`, `500`, `507`.

*   **`POST /generate/xyz-grid`**
    *   **Description:** Generates a grid of images by varying specified parameters across X, Y, and potentially Z axes. Calls underlying generation pipelines (currently T2I) for each cell.
    *   **Request Body:** `XYZGridRequest`
        *   Contains `base_parameters` (`DiffusionTaskBase`) and optional `x_axis`, `y_axis`, `z_axis` definitions (`AxisParameter`).
    *   **Response (Success - 200):** `XYZGridResponse`
        *   Contains `grid_results` (a list of `XYZGridResult` for each cell, including its parameters, image, or error) and echoed `request_params`.
    *   **Response (Error):** `400` (Invalid grid config), `422`, `500`, `507`.

*   **`POST /generate/inpainting`** (Future)
    *   **Description:** Generates image content within a masked region based on an initial image, mask, and prompt.
    *   **Request Body:** (To be defined - likely `InpaintingRequest` with `image_base64`, `mask_image_base64`, prompt, etc.)
    *   **Response:** (To be defined)

### Queue (`/queue`)

One worker renders jobs in order; Lab requests run ahead of waiting renders. Jobs (without input images) are kept in the database so the list survives a restart; jobs that were unfinished at shutdown come back as failed and can be retried.

*   **`POST /queue`**: queue jobs and return at once (`202`). Body: `kind` (`text_to_image`, `image_to_image` or `xyz_grid`), `payload` (the request body of the matching `/generate` endpoint), optional `label`, `count` (1–100, default 1) and `vary_seed` (default `true`: with a fixed seed, job *i* uses `seed + i`). Returns `{"jobs": [...]}`. Optional for other apps that queue sweeps:
    *   `group` (up to 120 characters): text-to-image and image-to-image jobs with the same group save their images into one gallery run (run type `group`, one output folder, the group as its title; the same group later adds to that run). Each job's `result.run_uuid` is the group's run.
    *   `tags` (up to 32): gallery tags for the job's images, marked as coming from the API (source `api`).
    *   `origin` (JSON object, up to 4 KB): where the job came from (app, run, item...), kept with each image (`origin` in `GET /history/outputs/{id}`).
*   **`GET /queue`**: `jobs` (running, waiting in order, then recent finished jobs), `running` (id or null) and `waiting` (count). A job has `id`, `kind`, `label`, `status` (`queued`, `running`, `completed`, `failed`, `cancelled`), `position` (when waiting), `progress` (`step`/`total`, and `item`/`items` for grids), `result` (`run_uuid`, `outputs` with gallery ids and seeds, `performance_ms`, `loras_skipped` when a LoRA matched no layer of the model, e.g. a LoRA for another model family: the image was made without it, and likewise `embeddings_skipped`), `error`, `retryable`, and the `group`, `tags` and `origin` it was queued with.
*   **`POST /system/unload`** (optional body `{"targets": [...]}`: `diffusion`, `vision`, `llm`, `caches`; default the first three): unloads after the running GPU job and frees VRAM. Returns `unloaded` (image models, as before), `freed` by kind, and `vram_before` / `vram_after` (`total_gb`, `free_gb`, `allocated_gb`, `reserved_gb`; null without CUDA). **`GET /system/memory`**: `device`, `vram`, `loaded` (`diffusion`, `vision`, `llm`: `name`, `detail`, `vram_mb`) and `caches` (counts).
*   **`POST /lab/style-check`** (`base_request`, `styles` up to 16, `positions`, `style_starts`, `num_seeds` 1–4, `feature_model`, `clip_model`; at most 32 variants): a queued Lab job. Returns `seeds`, `rows` per variant (`strength`, `strength_rel` against the seed-to-seed distance, `content`, `content_rel`, `consistency`, `tokens`, `chunks`, `notes`, `cells`), `cells` (every image with `image_base64` and `parameters`; `baseline` lists the unstyled ones), `seed_distance`, `baseline_content`, `baseline_consistency`, a contact sheet `image_base64`, `notes`. Saved as a gallery run (`lab_style_check`) with every image.
*   Every generation request takes `tiling` (`none`, `x`, `y`, `xy`): a seamless image (circular padding on SD 1.x/2.x and SDXL, latent rolling on SD3 and FLUX.1). Image parameters add `tiling_applied`, `tiling_method` and `tiling_notes` (e.g. rolling not available for a model).
*   Text-to-image requests take `linked_noise` (1–16): the starting noise is drawn as for a render that many times wider and taller (same seed) and averaged down by that factor, so this render starts from the coarse part of the bigger render's noise. Width and height should be multiples of 16. Image parameters add `linked_noise_applied` and `linked_noise_full_size`.
*   **`POST /prompt/tokens`** (`model_id`, `prompt`, `negative_prompt`, `prompt_syntax`): per prompt `tokens`, `limit` (75), `chunks` (lists of `t` text, `w` weight, `end` ends a word, `emb` embedding vector), `dropped` (plain text: cut off), `edited` (prompt editing shown as it ends); null for models without CLIP text encoders. The tokenizer only: no model is loaded.
*   **`POST /system/shutdown`** (`by`: `web` or `cli`): stops GRADIENT gracefully, like the first Ctrl+C (a running job stops at its next step). Only from this computer (403 otherwise), and only when it was started by `gradient serve` (409 otherwise). `GET /system/info` also returns `version`, `installed_version` and `install_is_stale`.
*   Every generation request takes `quantization` (`none`, `bnb-8bit`, `bnb-4bit`, `torchao-int8`, `torchao-int8-dynamic`, `torchao-fp8`, `gguf:<file>`, optionally with `+text`); empty uses the model's default (`performance.default_quantization`). **`GET /system/quantization`** (`model_id` optional) lists the options with `available`, `reason` and a `short` reason (backend missing, needs an NVIDIA GPU; with `model_id` also a GGUF for another model family, or bitsandbytes/GGUF on a single-file checkpoint), plus `model_family` and `single_file`, and the GGUF denoiser files found; `/system/models/diffusion` leaves those files out. `/system/info` shows each loaded pipeline's `quantization`.
*   Every generation request also takes `regions` (up to 8: `prompt`, `box` `[x0, y0, x1, y1]` as fractions of the image, `weight` (0–1, 1), `feather` (share of the side, 0.08)): regional prompts on SD 1.x/2.x and SDXL (each region's prompt predicted in its box at every step); image parameters add `regions_applied` (false on other models) and `regions_steps`.
*   Every generation request also takes `prompt_syntax`: `a1111` (default), `comfy` or `plain`. For SD 1.x/2.x and SDXL, the first two read weights (`(word:1.2)`, `[word]`), prompts past 75 tokens (75-token chunks), `BREAK`, prompt editing (`[from:to:when]`) and alternation (`[a|b]`) in the prompt and negative prompt; they differ in how weights are applied (A1111: scale and restore the chunk mean; ComfyUI: scale away from the empty prompt). `plain` passes the text to the pipeline (cut at 77 tokens). Plain prompts of up to 75 tokens are encoded by the pipeline itself in every mode. Image parameters add `prompt_tokens`, `prompt_chunks`, `prompt_weights_applied`, `prompt_schedule` / `negative_prompt_schedule` (`[[step, text], …]`), or `prompt_truncated` when a prompt was cut. Installed textual inversion embeddings whose token appears in a prompt are loaded by themselves (see `/system/models/embeddings/details`).
*   **Styles**: **`GET /styles`** lists the styles in the styles folder (`folder`, `files` with counts or a read `error`, `styles` with `name`, `group`, `prompt`, `negative_prompt`, `file`). **`POST /styles/import`** (`filename` `.csv`/`.json`, `content`) checks and saves a styles file (400 when it holds no styles). **`POST /styles/preview`** (`model_id`, `prompt`, `negative_prompt`, `styles`, `style_position`, `style_start`, `prompt_syntax`, `seed`) returns the prompts a render will use, `loras` from `<lora:…>` tags, `notes`, and for SD/SDXL `tokens` (`tokens`, `chunks`, `limit`) of each prompt. Generation requests take `styles` (names, in order; a single string is one name, `A + B` two, `none` none), `style_position` (`template`, `before`, `after`, `chunk`, `blocks`: SDXL, the styled prompt only in the style block, through a `prompt_injection` lane) and `style_start` (0–1). Image parameters add `styled_prompt`, `styled_negative_prompt`, `styles_missing`, `lora_tags`, `lora_tags_missing` and `loras_used` (LoRAs including those from tags).
*   **PBR maps**: **`GET /pbr/models`** (also `marigold`: `normals` and `intrinsics` checkpoints in `models/vision`; `POST /pbr/maps` takes `method: "marigold"`) lists the `pbr_net` checkpoints in `models/pbr` (`folder`, `models` with `name`, `size_mb`, `default`) and the networks published in [sandner-art/pbr-experiments](https://github.com/sandner-art/pbr-experiments) (`source`, `available` with `name`, `label`, `size_mb`, `about`, `installed`). **`POST /pbr/models/download`** (`name`) downloads one into `models/pbr`, checked by SHA-256 (400 for an unknown name or a mismatch). **`POST /pbr/maps`** (`output_id` or `image_base64`, `name`, `model` (`auto`), `method` (`hybrid`, `network`, `classical`), `seamless` (`auto`: the image's `tiling`; `none`, `x`, `y`, `xy`), `detail` (0–2, 0.35), `strength` (normal map, up to 8, 1)) writes a map set and returns `set_id`, `name`, `width`, `height`, `method`, `model`, `seamless`, `maps` (`kind`, `label`, `file`, `color`: sRGB colour data or linear data), `sidecar`, `light` (`azimuth_deg`, `elevation_deg`, `direction`), `height_range_px`, `notes`, `seconds`. It shares the GPU lock with renders. **`GET /pbr/maps/{set_id}/files/{file}`** serves one file; **`GET /pbr/maps/{set_id}/zip`** the set as a ZIP. **`POST /pbr/relight`** (`set_id`, `base` (`albedo`, or `picture` with `picture_base64`), `preset` (**`GET /pbr/relight/presets`** lists them with their lights), `options` (over the base's defaults: `lights` (`kind` `sun`/`lamp`, `x`, `y`, `height`, `color`, `intensity`), `ambient`, `ambient_color`, `normal_strength`, `ao_strength`, `specular`, `roughness`, `metallic`, `exposure`, `tile_x`, `tile_y`; the tiling defaults to the set's seamless axes)): the lit preview's lighting on the server; returns `image_base64`, `width`, `height`, `options`.
*   **`GET /queue/{id}/preview`**: the newest live preview of a running render as a JPEG (`404` until there is one). `progress.preview` counts previews (use it to refresh the image) and `progress.preview_step` is the step shown. Previews are an estimate of the finished image, mapped to RGB with a projection fitted to the model's VAE; set `performance.live_preview: false` to turn them off. Jobs also carry their settings as `payload` (input images left out).
*   **Test sweeps from ArtAgents as files** (`/sweeps`): for a LoRA test sweep exported by ArtAgents' LoRA Lab (`<run>.lora-sweep.json`, format `artagents.lora-sweep` v1).
    *   **`POST /sweeps/preview`**: body `sweep_text` (the file's exact text) and optional `lora_map` (LoRA key → local file). Returns the model (`model_found`, `model_defaults`), counts (`images`, `prompts`, `conditions`), each LoRA with `status` (`ok`: same sha256, `found_by_hash`: a renamed copy in the LoRA folders, `unverified`: found by name, the sweep has no hash, `missing`, `hash_mismatch`: a different file, refused), `ready`, `problems` and `results_dir`.
    *   **`POST /sweeps`**: same body; queues one text-to-image job per image (baseline first, one LoRA at a time) as one group with the tag `ArtAgents/LoRA test/<name>`; steps/CFG the sweep leaves open come from the model's recommended settings. `202` with `id`, `group`, `run_uuid`, `queued`; `400` with the problems.
    *   **`GET /sweeps`**, **`GET /sweeps/{id}`**: imported sweeps with job `counts`, `done`, `results_dir` and `written`.
    *   **`POST /sweeps/{id}/results`**: write the results folder now (also partial). It is written by itself when the sweep's last job finishes: the images plus `artagents-results.json` (`format` `artagents.lora-sweep-results`, `sweep_sha256`, `renderer`, `results` by job `index` with `file`, `seed`, `output_id`, `error`, `loras_skipped`) and a copy of the sweep file, under `<outputs>/sweeps/<run>-<sha8>/`.
*   **`GET /queue/events`**: server-sent events: a `snapshot` on connect, then `job` (a job changed), `removed` and `order` events.
*   **`GET /queue/{id}`**, **`POST /queue/{id}/cancel`** (removes a waiting job or stops a running one at the next step), **`POST /queue/{id}/move`** (`{"to": "top" | "up" | "down" | "bottom"}`), **`POST /queue/{id}/retry`** (queues a copy of a failed or cancelled job), **`DELETE /queue/finished`**.

### History / gallery (`/history`)

*   **`GET /history/outputs`**: images, newest first. Filters: `run` (run uuid), `model`, `run_type` (e.g. `text_to_image`, `xyz_grid`, `lab_*`), `q` (words in prompt or notes), `min_rating`, `favorite`, `tag`, `since`/`until` (ISO dates); `sort` (`newest`, `oldest`, `rating`), `offset`, `limit` (≤ 200). Returns `items`, `total` and `next_offset`.
*   **`GET /history/outputs/{id}`**: one image with its full `parameters`, `file_path` and `exists`. **`PATCH`** changes `rating` (1–5, 0 clears), `favorite`, `notes` and `tags` (replaces your own tags; tags from other sources stay). **`DELETE`** moves the file to `<outputs>/.trash/<run>/` and forgets it.
*   **`POST /images/read-settings`**: the image file as the request body (PNG, JPEG, WEBP; up to 64 MB). Returns `source` (`gradient`, `a1111`, `comfyui`, `invokeai`, `json` or null), `parameters` (GRADIENT request fields: what could be carried over, models and LoRAs matched to installed ones), `lab` (for Lab images: `tool`, `map`, `item`, `info`, `note`), `warnings` (what wasn't carried over), `fields` (every field of an A1111 settings line), `keys` (metadata fields found), `format`, `width`, `height`. No pixels are decoded for PNGs.
*   **`POST /history/outputs/bulk`**: `{"ids": [...], "action": "rate" | "favorite" | "add_tags" | "remove_tags" | "delete", "value": ...}`.
*   **`GET /history/outputs/{id}/image`** (`?download=true` for a download) and **`/thumb?size=256`** (WebP thumbnails, cached in `<outputs>/.thumbs`).
*   **`GET /history/facets`**: models, run types and tags with counts, plus the totals.
*   **`GET /history/runs`**: runs with status, model, prompt, image count, cover image ids and error. Finished runs with no images left are hidden unless `include_empty=true`. **`DELETE /history/runs/{uuid}`** moves the run's folder to the trash.

Tags record their `source` (`manual` for tags set in GRADIENT, `xmp` for keywords read from project sidecars, or a caption label) and an optional `confidence`. The bulk `remove_tags` action removes a tag from every source. `GET /history/outputs` also takes `project` (a project uuid); the single-image view adds `captions` (`source`, `text`, `updated`) and `projects` (`uuid`, `name`, `file_name`).

### Projects (`/projects`)

Project folders for other tools; see the [user guide](user_guide.md#project-folders-kurator-artagents-digikam).

*   **`GET /projects`**: `items` (`uuid`, `name`, `path`, `count`, `created`, `updated`, `last_sync`, `exists`, `options`) and `root` (the default folder for new projects: `paths.projects`, or `<data>/projects`; env `GRADIENT_PROJECTS_DIR`). **`GET /projects/{uuid}`**: one project.
*   **`POST /projects/export`**: `ids` *or* `filter` (gallery filter keys: `run`, `model`, `run_type`, `q`, `min_rating`, `favorite`, `tag`, `project`), plus `project` (uuid, to add to it) *or* `name` (and optional `path`) for a new one. Options: `sidecars` (default true), `model_keywords` (default true), `captions` (`none` or `prompt`), `link` (hard links). Returns `added`, `updated`, `kept_captions`, `kept_foreign_sidecars`, `missing_source`, `errors`, `project`, and `sync` when the project existed. A non-empty folder that isn't a project is refused (`400`).
*   **`POST /projects/{uuid}/sync`**: `caption_source` (label for `name.txt` captions, default `artagents`), `captions_as_tags`. Returns counts (`tags_added`, `tags_removed`, `ratings_changed`, `captions`), `renamed`, `missing`, `unknown_files`, `unreadable_sidecars`, `project`.
*   **`POST /projects/open`**: `{"path": ...}` adds an existing project folder (moved, or forgotten) and syncs it. **`DELETE /projects/{uuid}`** forgets a project; its folder stays.

### Experiments (`/experiments`)

An experiment groups runs under a question, with notes, a status and a log (`<data>/experiments/<slug>/log.jsonl`). While one is active, every job queued gets `meta.experiment` and the run it makes records `experiment_uuid`.

*   **`GET /experiments`**: `items` (`uuid`, `name`, `slug`, `question`, `notes`, `status` (`open`, `done`), `active`, `created`, `updated`, `source` (for imported ones: original `uuid`, `exported`, `gradient`), `runs`, `images`, `folder`), `active` (uuid or null), `root`.
*   **`GET /experiments/profiles`**: the experiments with a profile card (`files/profile.json` from the model, LoRA, embedding and style profiles), newest first: `uuid`, `name`, `updated`, `kind` (`model` or `adapter`), `card`.
*   **`POST /experiments`**: `name`, `question`, `activate` (default true). Returns the experiment as `GET /experiments/{uuid}` does.
*   **`GET /experiments/{uuid}`**: the experiment plus `run_list` (`run_uuid`, `run_type`, `status`, `start`, `end`, `images`, `model_id`, `quantization`, `prompt`) and `log` (the last 300 entries). Job entries have `job`, `kind`, `label`, `status`, `run_uuid`, `images`, `queued`, `waited_s`, `ran_s`, `model_id`, `quantization`, `error`, `request` (the payload without inline images) and `requeue`.
*   **`PATCH /experiments/{uuid}`**: any of `name`, `question`, `notes`, `status`. Marking the active experiment `done` deactivates it.
*   **`POST /experiments/{uuid}/activate`**, **`POST /experiments/deactivate`**: one active experiment at a time.
*   **`POST /experiments/{uuid}/runs`**: `run_uuids` and/or `output_ids` (adds those images' runs). **`DELETE /experiments/{uuid}/runs/{run_uuid}`** takes a run out.
*   **`GET /experiments/{uuid}/export?images=true`**: a zip with `experiment.json` (`format: "gradient-experiment"`, `version: 1`, `gradient`, `exported`, `images_included`, `experiment`, `runs` with `base_parameters` and `outputs`), `log.jsonl`, `results.csv` and, with images, `images/<run>/…` and other outputs under `runs/<run>/…`. A copy stays in the experiment's `exports/` folder.
*   **`POST /experiments/import?activate=false`**: the zip as the request body (`Content-Type: application/zip`). Creates a new experiment (`source` set; the name gets "(imported)" if one with that name exists), copies its images into `<outputs>/imported/<slug>/` as gallery runs, and appends the original log (entries marked `imported`). Files outside the archive's folders are ignored; a zip from a newer format version is refused (`400`).
*   **`POST /experiments/{uuid}/requeue`**: queues every logged job again (identical requests once), into this experiment. Returns `queued` (job ids) and `skipped` (jobs that needed an input image, or an unknown kind).
*   **`DELETE /experiments/{uuid}`**: deletes the experiment; its runs and images stay, so does its folder.

`GET /history/outputs` and `POST /projects/export` (`filter`) take `experiment` (uuid); `GET /history/facets` adds `experiments` (`uuid`, `name`, `count`).

*   **`POST /experiments/{uuid}/files?name=report.md`**: keep a file with the experiment (request body; names without folders). **`GET /experiments/{uuid}/files/{name}`** returns it; `GET /experiments/{uuid}` lists `files` (`name`, `size`, `modified`). Files are exported and imported with the experiment.
*   **`POST /experiments/{uuid}/log`**: `{"message": "...", "data": {...}}`, a `message` line in its log.
*   **`X-Gradient-Experiment: <uuid>`** (any request): the jobs it queues belong to that experiment, whatever is active.

### Scripts (`/scripts`)

Experiment scripts: Python files with a docstring (title, description), a `PARAMETERS` dict literal and `run(ctx, **params)`; built in, or in `<data>/scripts/`. They run as separate processes (`python -m gradient.experiments.runner`) talking to this API.

*   **`GET /scripts`**: `scripts` (`id` like `builtin.linked_noise` or `user.my_script`, `title`, `description`, `parameters`, `source`, `path`, `error`) and `folder` (where yours go). Parameters are read from the source; nothing is run.
*   **`POST /scripts/{id}/run`**: `{"params": {...}, "experiment": uuid | null}` (null: a new experiment named after the script). Parameters are checked first (`400` with every problem). Returns the run: `id`, `status` (`running`, `done`, `failed`, `stopped`), `returncode`, `seconds`, `log_file`, `tail` (last output lines). Output goes to `<experiment folder>/scripts/<time>-<script>.log`; the experiment's log gets `script_started` and `script_finished`.
*   **`GET /scripts/runs?experiment=`**, **`GET /scripts/runs/{id}`** (400 lines of output), **`POST /scripts/runs/{id}/stop`**. Runs are remembered until the app restarts; running scripts stop with the app.

### Lab (`/lab`)

Every PNG in a Lab response carries text chunks: `grad_parameters` (the settings of the render it belongs to, plus `lab_tool`, `lab_map` (the response key without `_base64`, nested keys dotted, e.g. `maps.heatmap`), `lab_item` (scalar fields of its list item), `lab_info` (the response's scalar fields) and, where useful, `lab_note`) and the A1111 `parameters` summary. WEBP thumbnails are left as they are.

Research tools; see the [user guide](user_guide.md#lab) for what they measure. All take a `base_request` (a `Text2ImageRequest`) and return base64 PNG images. Each result is also saved to the gallery as a run (`run_type` `lab_taylor`, `lab_attention`, `lab_concept_attention` or `lab_token_ablation`; the run folder holds the image, the maps and `report.json`), and responses include `run_uuid`.

*   **`POST /lab/sensitivity`**: `base_request`, `parameter` (`guidance_scale`, `num_inference_steps`, `lora_weight` with `lora_index`, `word_weight` with `word`, `style_start` with `base_request.styles`), `values` (2–16; default a range per parameter), `feature_model`. Returns `renders` (`value`, `image_base64`, `parameters`, `drift` and `feature_drift` from the reference render), `pairs` (`low`, `high`, `rate` = mean pixel change per unit, `feature_rate` = DINO distance per unit, `jump`, `map_base64` on one scale for the sweep), `reference_value` (the value closest to the base settings), `summary`, `notes`. Renders are saved to the gallery.
*   **`POST /lab/variance-map`**: `base_request`, `at` (fractions of the run: 0 = new seeds), `branches` (2–16), `seed`, `feature_model`. Returns `points` (`step`, `spread` = mean per-pixel std, `feature_spread`, `map_base64`, `overlay_base64`, `feature_map_base64`, `mean_image_base64`, `images_base64`), `summary`.
*   **`POST /lab/guidance-map`**: `base_request` (CFG above 1). Returns `map_base64` and `overlay_base64` (Σ σ·w·|cond − uncond|), `phases` (early, middle, late), `push` (share per step), `disagreement` (mean |cond − uncond| per step), `method` (`batched`, or `two calls` for a guider such as FLUX.3 base's, or true CFG; the predictions are paired by their latents and timestep), `summary`. `400` for guidance-distilled models.
*   **`POST /lab/explore/start`** also returns the settle-time map: `settle_map_base64`, `settle_overlay_base64`, `settled` (share settled after each step), `settle_median`.
*   **`POST /lab/taylor-preview`**: image plus ∂image/∂(guidance scale). `method`: `auto` (exact JVP on SD 1.x/SDXL, else finite differences), `jvp`, `finite_difference`; optional `delta`. Returns `base_image_base64`, `tangent_png_base64` (value = 128 + 127·t / `tangent_scale`), `tangent_scale`, `magnitude_heatmap_base64`, `mean_abs_tangent`, and `note` (set when `auto` fell back from the JVP to finite differences, with the reason).
*   **Explorer** (`/lab/explore/*`). Every request carries the render to explore: `base_request` (give a `seed`; a random one is returned by `start`), optionally `init_image_base64` + `strength` for an image-to-image render, or `source_image_base64` to explore a picture as it is (its path is made from the picture, resized to the request's size; branches keep its pixels outside the region exactly; not both), and `path`: the branches taken so far (`ExploreOp`: `step`, `mask_base64` (PNG, white or opaque = region; null = whole image), `kind` (`seed`, `prompt`, `mix`, `lora`), `seed`, `prompt`, `mix_prompt`, `mix_weight`, `lora_weight`, `lock_low`, `label`). Trajectories are cached by settings and path, and a path replays exactly.
    *   **`POST /lab/explore/start`** (`frames`): the image at the end of the path, `steps`, the effective `scheduler`, the `prompt` in effect, and `frames` (the denoised estimate at a few steps and where it still changes). Not saved.
    *   **`POST /lab/explore/map`** (`mask_base64`, `steps` or `num_steps`, `branches` per step, `seed`, `feature_model`): `points` per step (`change` relative to step 0, `distance`, `spread`, the free `estimate`, branch thumbnails, a heatmap), `window`, `suggested` steps (`big`, `variations`, `details`), `estimate_error`, `estimate_correlation`, `metric` (`dino` or `pixels`), `summary`, an overview `image_base64`. Saved as a `lab_explore_map` run.
    *   **`POST /lab/explore/tokens`** (`mask_base64`, `method`: `auto`, `attention`, `ablation`; `max_words`, `alternatives`, `feature_model`): `words` with `score` (0–1), `strength`, `lift` (concentration in the region), `alternatives` and an overlay. Not saved.
    *   **`POST /lab/explore/branches`** (`mask_base64`, `step`, `guidance_inside` and `guidance_outside` (spatial CFG: absolute scales inside and outside the region; models with CFG, batched or as a second pass; `feature_note` says when it did nothing), `lock_low` (2–16: the region keeps the parent's low frequencies, blocks of that many latent pixels, and gets new detail), `branches`: 1–12 specs with `kind` and its fields; seeds default to seed+1000, +1001… for `seed` branches and seed+1000 for the others): `branches` with `label`, `op` (append it to `path` to continue), `image_base64`, `parameters` (incl. `explore_path`; `explore_picture` for branches of a picture), `change`, `outside_change`, `sharpness` (fine detail in the region compared with the image) and `seam` (edges on the region's border against edges beside it; about 1 = no visible seam). Saved as a `lab_explore_branches` run; each branch is a gallery image whose parameters hold its path.
*   **Zoom in** (`/lab/fix/*`), built on exploring a picture:
    *   **`POST /lab/fix/zoom`** (`image_base64`, `mask_base64`, `context` (margin as a share of the region's size, default 0.5), `size` (longer side, the model's size), `max_factor`): the crop upscaled (`image_base64`, `width`, `height`), the region in it (`mask_base64`), its `box` in the image (x0, y0, x1, y1) and the `factor`. Image work only; not queued, not saved. Explore the crop with `source_image_base64`.
    *   **`POST /lab/fix/canvas`** (`image_base64`, `move`: `pan` with `dx`, `dy` (fractions of the width and height, rounded to 8 px; + = right/down) or `out` with `factor` (1.1–4); `ring` (px of the kept part redrawn along the seam, default 16)): the new view (`image_base64`, same size, the new part pre-filled from the kept part's edges), the region to generate (`mask_base64`), the kept part's box (`known`). Image work only. Explore the view with `source_image_base64` and branch the region from step 0.
    *   **`POST /lab/fix/detect`** (`image_base64`, `targets` (`faces`, `eyes`, `hands`, `text` or any phrase), `detector` (default `lab.detector_model`, else the first installed; `GET /lab/detectors` lists them), `threshold`, `overlap` (boxes overlapping more are merged), `max_regions`, `min_size` (px), `grow` (the mask's margin around a box)): `regions` (`label`, `score`, `box` `[x0, y0, x1, y1]`, `phrase`, `mask_base64`), `detector`, `width`, `height`. 400 when no detector is installed.
    *   **`POST /lab/fix/auto`** (`base_request`, `image_base64`, `regions` (`mask_base64`, `label`, `prompt`) or `find` (targets for the detector) with `detector` / `threshold`, `candidates` (1–8), `step_fraction` (where branches start), `lock_low` (structure kept), `context` (zoom margin), `max_regions`): each region zoomed in, candidates branched, the best by `score` (log₂ detail − change/20 − seam above 1.3) pasted back. Returns `image_base64`, `width`, `height`, `regions` (`label`, `box`, `factor`, `chosen`, `candidates`: `score`, `detail`, `identity`, `seam`, `image_base64`), `detector`, `seed`, `parameters`. Queued as a `fix_auto` job.
    *   **`POST /lab/fix/roll`** (`image_base64`, `x`, `y` (axes to shift by half), `band` (px of the marked seam band), `mark`): the shifted image, `mask_base64` (the seams in the middle, when `mark`), `width`, `height`, `seams` (`x`, `y`: the input's seam scores, 1 = none). Shifting the result again puts it back.
    *   **`POST /lab/fix/orbit`** (`image_base64`, `yaw`, `pitch` (degrees, ±20), `depth_base64` (grey, white = near: a PBR height map) with `depth_label`, else `depth_model` (an installed depth model), `focus` (the nearness that stays; default the median), `parallax` (relief scale), `ring`): the turned view with what was hidden pre-filled (`image_base64`), `mask_base64` (to draw: the holes and a ring), `depth_base64`, `view_depth_base64` (the depth moved with the view), `depth_model`, `holes` (share), `max_shift` (px). 400 without depth. `/lab/fix/refocus` also takes `depth_base64` and `depth_label` instead of a depth model.
    *   **`POST /lab/fix/redraw`** (`image_base64`, `mask_base64`, `model_id` (any installed diffusion model; `GET /lab/redraw-models` says how each can redraw: `engine` `inpaint` / `edit` / null, `inpaint`, `edit`, `dedicated`, `pipeline`, `note`), `prompt` (inpaint: what the region shows; edit: the instruction), `negative_prompt`, `mode` (`auto`, `inpaint`, `edit`), `candidates` (1–8), `seed`, `steps`, `guidance`, `strength` (inpaint), `size` (longer side to draw at; default the model's catalog size, then its family's), `feather`, `quantization`): an `ExploreBranchesResponse` whose branches have `op.kind` `redraw` (they open as a picture; a path ending in one is refused) and `parameters.redraw` (`engine`, `pipeline`, `work_size`, `strength`, `score`). Queued as a `lab_redraw` job; the branches are saved to the gallery. `/lab/fix/auto` takes `redraw_model` and `redraw_strength` (0.6) to draw its candidates this way.
    *   **`POST /lab/fix/refocus`** (`image_base64`, `mask_base64` (what should be in focus), `focus` (nearness 0–1, overrides the region), `aperture` (largest blur diameter in px per 512 px), `depth_of_field` (nearness range kept sharp), `use_depth`, `depth_model` (an installed vision model, Depth Anything V2 or 3; default: `lab.depth_model`, else the first installed; `GET /lab/depth-models` lists them)): the refocused `image_base64`, `focus`, `depth_base64` (white = near), `depth_model`, `in_focus_mask_base64` (newly in focus but soft: deblur), `revealed_mask_base64` (behind blurred foreground edges), `sharpness`, `note`, `parameters`. Saved as a `lab_refocus` run.
    *   **`POST /lab/fix/paste`** (`image_base64`, `patch_base64` (any size, fitted to `box`), `box`, `mask_base64` (the region in the image), `feather`, `match_colour` (0–1), `base_request` (settings saved with the result), `label`): the image with the patch in the region only (`image_base64`), `change`, `sharpness`, `parameters` (with `explore_picture` and `fix`). Saved as a `lab_fix_paste` run.
    *   **`POST /lab/fix/upscale`** (`base_request`: model, prompt, steps, sampler, seed, and its size is the tile size; `image_base64`, `factor` (1–4), `overlap`, `step` (default 55 % in), `lock_low` (default 4)): `image_base64`, `width`, `height`, `tiles`, `step`, `seed`, `parameters` (with `upscale`). Queued like a render; saved as a `lab_fix_upscale` run.
*   **`POST /lab/embed`**: embeddings for other apps' metrics (ArtAgents scores LoRA tests with it). Body: `images` (up to 64 base64 PNG/JPEG/WEBP, data: URLs work), `output_ids` (gallery images), `texts` (up to 256) and `feature_model` (a vision model by folder name or Hub id; default the Lab's DINOv3/DINOv2). DINO models embed images only (the global CLS feature); CLIP and SigLIP models embed images and texts in one space (`texts` with a DINO model is a `400`). Returns `model`, `kind` (`dino` or `clip`), `dim`, `image_embeddings` (L2-normalized, `images` then `output_ids`), `text_embeddings` and a `note` when the default model fell back. Shares the GPU lock with renders (it runs between them) and is not saved.
*   **`POST /lab/quantization-report`**: `base_request`, `variants` (1–4 quantizations), `reference` (default `none`), `num_seeds` (2–8), `taylor` (default true), `feature_model`. Returns per variant `weights_mb`, `denoiser_mb`, `load_seconds`, `seconds_per_image`, `peak_memory_mb`, `psnr`, `ssim`, `mean_abs_diff`, `feature_distance`, `relative_change` (feature distance / distance between two reference seeds), `taylor_cosine`, `verdict`, `strip_base64`, `error`; plus `seeds`, `seed_spread`, `summary` and the overview `image_base64`. Runs as a normal-priority queue job and is saved as a `lab_quantization` run.
*   **`POST /lab/attention-maps`**: per-word cross-attention maps (SD 1.x/SDXL). Fields `words` (default: every word), `layers` (glob, default `*attn2`), `start`/`end` (fractions of the steps). Returns `image_base64` and `maps` (`word`, `token_positions`, `attention_share`, `heatmap_base64`, `overlay_base64`).
*   **`POST /lab/concept-attention`**: ConceptAttention maps for multi-modal DiTs (FLUX.1, FLUX.2, SD3/3.5). Fields `concepts` (default: content words of the prompt plus "background"), `blocks` (e.g. `"9-18"`, `"all"`; default: the deeper half of the double-stream blocks), `start`/`end`. Returns `image_base64`, `segmentation_base64` and `concepts` (`concept`, `color`, `area`, `mean_probability`, `heatmap_base64`, `overlay_base64`), plus `blocks_recorded`, `num_blocks`, `steps_recorded`. UNet models get a `400` pointing to `/lab/attention-maps`.
*   **`POST /lab/token-ablation`**: leave-one-word-out influence. Fields `mode` (`remove_word` or `mask_embedding`), `words` (default: content words), `max_words`, `feature_model` (default DINOv3 ViT-S/16, falling back to DINOv2-small). Returns `results` ranked by `patch_distance`, each with `global_distance`, `heatmap_base64`, `overlay_base64`, `ablated_image_base64`.
*   **`GET /lab/layers?model_id=...`**: the model's attention layers (`name`, `kind`: self/cross/joint), suggested glob patterns for `modulation` targets and attention maps, and `concept_blocks` (double-stream blocks for ConceptAttention; 0 when the model has none). Loads the model.

Errors: `400` for requests the model can't do (e.g. JVP on a DiT model, unknown words, no matching layers), `422` for invalid fields, `507` when out of memory.

### LLM (`/llm`)

Handles interactions with Large Language Models.

*   **`POST /llm/chat/completions`**
    *   **Description:** Processes a chat history and generates a completion from a specified LLM (currently GGUF). Supports streaming (Server-Sent Events) and non-streaming responses.
    *   **Request Body:** `ChatCompletionRequest`
        *   Includes `messages` (history), `llm_config` (`model_id`, context size, layers, etc.), generation parameters (`temperature`, `top_p`, etc.), and `stream` flag.
    *   **Response (Non-Streaming - 200):** `ChatCompletionResponse`
        *   Contains the generated `choices` (including the message), `usage` statistics.
    *   **Response (Streaming - 200):** `text/event-stream`
        *   Sends JSON chunks (`ChatCompletionChunk`) via SSE.
    *   **Response (Error):** `422`, `500`, `507`.

### Presets (`/presets`)

Manages saved parameter presets for models.

*   **`POST /presets`**
    *   **Description:** Creates a new user-defined preset for a specific model.
    *   **Request Body:** `PresetCreate`
        *   Includes `model_identifier`, `preset_name`, `settings` (`PresetSetting` dictionary), `description`.
    *   **Response (Success - 201):** `PresetRead` (the created preset with its ID).
    *   **Response (Error):** `409` (Conflict - Preset name exists for model), `422`, `500`.

*   **`GET /presets`**
    *   **Description:** Lists all presets, optionally filtered by `model_identifier`.
    *   **Query Parameters:** `model_identifier` (string, optional).
    *   **Response (Success - 200):** `List[PresetRead]`.
    *   **Response (Error):** `500`.

*   **`GET /presets/{preset_id}`**
    *   **Description:** Retrieves a specific preset by its database ID.
    *   **Path Parameters:** `preset_id` (integer).
    *   **Response (Success - 200):** `PresetRead`.
    *   **Response (Error):** `404` (Not Found), `422`, `500`.

*   **`DELETE /presets/{preset_id}`**
    *   **Description:** Deletes a specific *user-defined* preset by its database ID. System presets cannot be deleted.
    *   **Path Parameters:** `preset_id` (integer).
    *   **Response (Success - 204):** No content.
    *   **Response (Error):** `403` (Forbidden - trying to delete system preset), `404` (Not Found), `422`, `500`.

*   **`PUT /presets/{preset_id}`** (Future)
    *   **Description:** Updates an existing user-defined preset.

### System Info (`/system`)

Provides information about the system environment and available resources.

*   **`GET /system/models/diffusion`**
    *   **Description:** Lists diffusion models (checkpoints and diffusers formats) found by scanning configured model directories.
    *   **Response (Success - 200):** `List[str]` (list of model filenames/directory names).
    *   **Response (Error):** `500`.

*   **`GET /system/models/loras`**
    *   **Description:** Lists LoRA files found by scanning the configured LoRA directory.
    *   **Response (Success - 200):** `List[str]`.
    *   **Response (Error):** `500`.

*   **`GET /system/models/embeddings`**
    *   **Description:** Lists Textual Inversion embedding files found by scanning the configured embeddings directory.
    *   **Response (Success - 200):** `List[str]`.
    *   **Response (Error):** `500`.

*   **`GET /system/models/embeddings/details`** (`model_id` optional)
    *   **Description:** The installed embeddings with `name`, `token` (write it in a prompt to use the embedding), `family` (`sd1`, `sd2`, `sdxl` or null) and `family_label`, `vectors`, `error` (unreadable file), and `fits` for the model (`true`/`false`, null when a family is unknown). Also `model_family`.
    *   Rendering loads the installed embeddings whose token appears in the prompt or negative prompt (and those in `embeddings`). Ones that don't fit the model are not loaded: the image's parameters list them in `embeddings_skipped` (with `embeddings_skipped_reasons`) and the job's result in `embeddings_skipped`.

*   **`GET /system/resolutions`**: the recommended sizes from `config/resolutions.yaml`: `families` (`label`, `sizes` as `[width, height]`, `note`; `like` resolved) and `match` (`pattern`, `family`: name patterns for checkpoints without a family; the last, `.`, is the fallback).
*   **`GET /system/schedulers`**
    *   **Description:** Attempts to dynamically list available `diffusers` scheduler class names. Includes "Default". May fall back to a static list if dynamic discovery fails.
    *   **Response (Success - 200):** `List[str]`.
    *   **Response (Error):** `500`.

### Visualization (`/visualize`) (Experimental/Basic)

Endpoints related to generating data for visualizations.

*   **`POST /visualize/latent-space`**
    *   **Description:** Generates data points for visualizing latent space using UMAP projection. Optionally decodes latents for image previews.
    *   **Request Body:** `LatentSpaceVizRequest`
        *   Includes `model_id`, `vae_id`, `num_samples`, `seed`, `generate_previews`, `preview_resolution`, `projection_method` (currently UMAP).
    *   **Response (Success - 200):** `LatentSpaceVizResponse`
        *   Contains list of `points` (each with `x`, `y`, `z`?, `image_preview_base64`?) and metadata.
    *   **Response (Error):** `422`, `500`, `507`.

*   **`POST /visualize/parameter-sensitivity`**
    *   **Description:** Analyzes sensitivity to a specific parameter (placeholder/experimental).
    *   **Request Body:** `SensitivityAnalysisRequest`
    *   **Response:** `SensitivityAnalysisResponse`
    *   **Response (Error):** `400`, `422`, `500`, `507`.

## Future Endpoints

*   ControlNet generation endpoints.
*   Endpoints for managing background tasks (queue status, results).
*   Endpoints for managing model downloads or configuration.
*   Endpoints related to specific research experiments.

## Describe and session state

*   **`POST /describe`** (`image_base64`, `backend` (`ollama`, `openai`, `local`; default `describe.backend`), `model` (default `describe.<backend>_model`, else the first vision model there), `style` (`prompt`, `tags`, `detailed`, `scene`: what surrounds the subject, for outpainting), `instruction` (asked instead of the style's), `temperature`, `max_tokens`): `text` (cleaned: no preamble, quotes or thinking), `backend`, `model`, `performance_ms`. Local models run on the GPU queue.
*   **`GET /describe/models`**: `local` (vision-language models in `models/vision`), `ollama` (models with the vision capability; `null` when Ollama didn't answer), `openai` (the server's models; `null` when it didn't answer), `backend`, `errors`.
*   **`GET /ui/state`**, **`PUT /ui/state`** (any JSON object, up to 64 MB; written atomically to `data/ui_state.json`), **`DELETE /ui/state`**: the web UI's session state. The UI owns its shape (named parts: `ui`, `t2i`, `i2i`, `lab`, `explore`, `explorer`, `maps.pane`, `chat`...).
*   **Samplers**: `scheduler_id` takes a class name with options, `Name(timestep_spacing=trailing)` or `Name(use_karras_sigmas=true)`; `LCMScheduler` and `TCDScheduler` are offered for SD 1.x / 2.x / SDXL models. `GET /system/schedulers?model_id=` lists them for a loaded model.
