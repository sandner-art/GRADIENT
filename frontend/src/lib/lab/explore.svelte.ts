// frontend/src/lib/lab/explore.svelte.ts
// The explorer's session, shared by the Lab tool and the Explore mode beside the render
// forms: the render being explored (settings + path of branches taken), the region, and
// the latest map, word suggestions and branches.

import { post } from '#lib/apiClient.js';
import { lab, runLabJob } from '#lib/lab/labState.svelte.js';
import type {
	ExploreBaseBody,
	ExploreBranch,
	ExploreBranchesResponse,
	ExploreBranchSpec,
	ExploreMapResponse,
	ExploreOp,
	ExploreStartResponse,
	ExploreTokensResponse,
	DetectResponse,
	FixAutoResponse,
	FixCanvasResponse,
	FixOrbitResponse,
	FixRollResponse,
	FixPasteResponse,
	FixUpscaleResponse,
	FixZoomResponse,
	RedrawModel,
	RefocusResponse,
	Text2ImageRequest
} from '#lib/types.js';
import { emptyPanorama, placeView, type Panorama } from '#lib/lab/panorama.js';
import { describeSettings } from '#lib/stores/describe.svelte.js';
import { apiErrorMessage } from '#lib/utils/format.js';

export interface ExploreSession {
	base_request: Text2ImageRequest;
	init_image_base64: string | null;
	strength: number | null;
	/** a picture explored as it is: its steps are made from it, not rendered */
	source_image_base64?: string | null;
	path: ExploreOp[];
	/** where it came from, for the heading ("Lab settings", "image #12") */
	source: string;
}

/** A zoom into a region: where it came from, to paste the fixed crop back into. */
export interface ZoomFrame {
	/** the session zoomed from, its region and step */
	session: ExploreSession;
	mask: string | null;
	step: number;
	/** the image zoomed from (base64 PNG) */
	image: string;
	/** the crop in that image: x0, y0, x1, y1 */
	box: number[];
	factor: number;
}

export const explore = $state<{
	session: ExploreSession | null;
	/** zooms in, innermost last (empty: not zoomed) */
	zooms: ZoomFrame[];
	/** the latest tiled upscale */
	upscaled: FixUpscaleResponse | null;
	/** the panorama the pans build (null: no pans yet) */
	panorama: Panorama | null;
	/** the latest refocus: its depth and the masks to redraw */
	refocused: RefocusResponse | null;
	/** regions the detector found in the current image */
	found: DetectResponse | null;
	/** depth that came with the picture (a PBR set's height map; white = near), used by
	 *  Refocus and Turn instead of a depth model */
	depth: { image: string; label: string } | null;
	/** the picture is a seamless texture shifted by half (its seams in the middle) */
	seamShift: { x: boolean; y: boolean; seams: { x: number; y: number } } | null;
	/** the latest Auto fix: what it chose per region */
	autofix: FixAutoResponse | null;
	start: ExploreStartResponse | null;
	/** the region as a PNG data URL (white = region); null = the whole image */
	mask: string | null;
	map: ExploreMapResponse | null;
	tokens: ExploreTokensResponse | null;
	branches: ExploreBranchesResponse | null;
	/** the step new branches start from */
	step: number;
	error: string | null;
}>({
	session: null,
	zooms: [],
	upscaled: null,
	panorama: null,
	refocused: null,
	found: null,
	autofix: null,
	depth: null,
	seamShift: null,
	start: null,
	mask: null,
	map: null,
	tokens: null,
	branches: null,
	step: 0,
	error: null
});

/** Keys of saved settings that make a render request (as in "Use settings"). */
const REQUEST_KEYS = [
	'model_id',
	'prompt',
	'negative_prompt',
	'width',
	'height',
	'num_inference_steps',
	'guidance_scale',
	'seed',
	'scheduler_id',
	'loras',
	'embeddings',
	'vae_id',
	'quantization',
	'prompt_syntax',
	'styles',
	'style_position',
	'style_start',
	'tiling'
] as const;

/** A render request from an image's saved parameters (null-safe, constant guidance). */
export function requestFromParams(params: Record<string, unknown>): Text2ImageRequest {
	const out: Record<string, unknown> = { num_outputs: 1 };
	for (const key of REQUEST_KEYS) if (params[key] !== undefined) out[key] = params[key];
	out.prompt_syntax ??= 'plain'; // renders before 0.10 read prompts as plain text
	if (typeof out.guidance_scale !== 'number') delete out.guidance_scale;
	if (out.quantization === 'none') out.quantization = null;
	return out as unknown as Text2ImageRequest;
}

/** The saved path of an explorer branch image (its parameters.explore_path). */
export function pathFromParams(params: Record<string, unknown>): ExploreOp[] {
	const path = params.explore_path;
	return Array.isArray(path) ? (path as ExploreOp[]) : [];
}

function body(): ExploreBaseBody {
	const s = explore.session;
	if (!s) throw new Error('Nothing to explore yet');
	return {
		base_request: s.base_request,
		init_image_base64: s.init_image_base64,
		strength: s.strength,
		source_image_base64: s.source_image_base64 ?? null,
		path: s.path
	};
}

function clearResults(keepRegion = false) {
	explore.start = null;
	explore.map = null;
	explore.tokens = null;
	explore.branches = null;
	if (!keepRegion) explore.mask = null;
	explore.error = null;
}

/** Begin exploring a render (replaces the current session). */
export function openSession(session: ExploreSession) {
	explore.session = session;
	explore.zooms = [];
	explore.upscaled = null;
	explore.panorama = null;
	explore.refocused = null;
	explore.found = null;
	explore.autofix = null;
	explore.depth = null;
	explore.seamShift = null;
	clearResults();
	explore.step = 0;
}

async function run<T>(label: string, fn: () => Promise<T>): Promise<T | null> {
	explore.error = null;
	return runLabJob(label, async () => {
		try {
			return await fn();
		} catch (e) {
			explore.error = apiErrorMessage(e);
			return null;
		}
	});
}

/** Render (or replay) the current end of the path and show how it formed. */
export async function loadImage(): Promise<boolean> {
	const res = await run('Rendering the image to explore…', () =>
		post<ExploreStartResponse>('/lab/explore/start', { ...body(), frames: 8 })
	);
	if (!res) return false;
	explore.start = res;
	if (explore.session) explore.session.base_request.seed = res.seed;
	explore.step = Math.min(explore.step || Math.round(res.steps * 0.4), res.steps - 1);
	return true;
}

/** Where can the region still move? Branches at several steps, measured. */
export async function measure(numSteps = 6, branches = 3, featureModel: string | null = null) {
	const res = await run(`Branching at ${numSteps} steps × ${branches}…`, () =>
		post<ExploreMapResponse>('/lab/explore/map', {
			...body(),
			mask_base64: explore.mask,
			num_steps: numSteps,
			branches,
			feature_model: featureModel
		})
	);
	if (res) {
		explore.map = res;
		explore.step = res.suggested.variations;
	}
}

export async function suggestWords(
	method: 'auto' | 'attention' | 'ablation' = 'auto',
	alternatives = 6
) {
	const res = await run('Finding the words that act here…', () =>
		post<ExploreTokensResponse>('/lab/explore/tokens', {
			...body(),
			mask_base64: explore.mask,
			method,
			alternatives
		})
	);
	if (res) explore.tokens = res;
}

export interface BranchOptions {
	/** keep the region's coarse structure: blocks of this many latent pixels (null = off) */
	lockLow?: number | null;
	/** spatial guidance: CFG inside and outside the region (null = the render's) */
	guidanceInside?: number | null;
	guidanceOutside?: number | null;
}

export async function renderBranches(
	specs: ExploreBranchSpec[],
	featureModel: string | null = null,
	opts: BranchOptions = {}
) {
	if (!specs.length) {
		explore.error = 'Pick at least one branch (variations, a word, a mix or a LoRA weight).';
		return;
	}
	const res = await run(`Rendering ${specs.length} branches from step ${explore.step}…`, () =>
		post<ExploreBranchesResponse>('/lab/explore/branches', {
			...body(),
			mask_base64: explore.mask,
			step: explore.step,
			branches: specs,
			feature_model: featureModel,
			lock_low: opts.lockLow ?? null,
			guidance_inside: opts.guidanceInside ?? null,
			guidance_outside: opts.guidanceOutside ?? null
		})
	);
	if (res) explore.branches = res;
}

/** Step into a branch: it becomes the image, the path grows by one. A branch another model
 * redrew has no path: it opens as the picture (zooms and the panorama stay). */
export async function continueFrom(branch: ExploreBranch) {
	const s = explore.session;
	if (!s) return;
	if (branch.op.kind === 'redraw') {
		const { zooms, panorama, depth, seamShift } = explore;
		const mask = explore.mask;
		const w = s.base_request.width ?? 512;
		const h = s.base_request.height ?? 512;
		openPicture(
			`data:image/png;base64,${branch.image_base64}`,
			w,
			h,
			s.base_request,
			`${branch.label} · ${s.source}`,
			Math.max(w, h)
		);
		explore.zooms = zooms;
		explore.panorama = panorama;
		explore.depth = depth; // same view: its depth still fits
		explore.seamShift = seamShift;
		explore.mask = mask;
		await loadImage();
		return;
	}
	s.path = [...s.path, branch.op];
	clearResults(true);
	await loadImage();
}

/** A picture's prompt: it guides the new parts only. Starts again from the picture. */
export async function setPicturePrompt(prompt: string) {
	const s = explore.session;
	const text = prompt.trim();
	if (!s?.source_image_base64 || !text || text === s.base_request.prompt) return;
	s.base_request.prompt = text;
	s.path = [];
	clearResults(true);
	await loadImage();
}

/** Go back to an earlier point of the path (0 = the original render). */
export async function backTo(length: number) {
	if (!explore.session) return;
	explore.session.path = explore.session.path.slice(0, length);
	clearResults(true);
	await loadImage();
}

export const busy = () => lab.busy !== null;

/**
 * Open a session for a saved image (its parameters), continuing its explorer path if it
 * is a branch. Image-to-image renders need their input image. Returns a problem or null.
 */
export function openFromParams(
	params: Record<string, unknown>,
	source: string,
	initImage: string | null = null
): string | null {
	const request = requestFromParams(params);
	if (!request.model_id || !request.prompt) return 'This image has no saved settings to explore.';
	if (params.explore_picture)
		return 'This branch was explored from a picture: explore it as a picture.';
	if (params.custom_sigmas) return "Images rendered with custom sigmas can't be explored yet.";
	const strength = typeof params.strength === 'number' ? params.strength : null;
	const i2i = params.explore_image_to_image as { strength?: number } | undefined;
	const needsInit = strength !== null || i2i !== undefined;
	if (needsInit && !initImage)
		return 'This is an image-to-image render: explore it from the Image-to-Image preview, which has its input image.';
	openSession({
		base_request: request,
		init_image_base64: needsInit ? initImage : null,
		strength: needsInit ? (strength ?? i2i?.strength ?? null) : null,
		path: pathFromParams(params),
		source
	});
	return null;
}

/** A picture's render size: its aspect, the longer side at most `longest`, multiples of 16. */
export function pictureSize(
	width: number,
	height: number,
	longest: number
): { width: number; height: number } {
	const scale = Math.min(1, longest / Math.max(width, height, 1));
	const round = (v: number) => Math.max(64, Math.round((v * scale) / 16) * 16);
	return { width: round(width), height: round(height) };
}

/**
 * Explore a picture as it is (any image, rendered here or not): the steps are made from the
 * picture, so branches keep every pixel outside the region. `request` gives the model and the
 * prompt that guides the new parts; its size follows the picture.
 */
export function openPicture(
	image: string,
	width: number,
	height: number,
	request: Text2ImageRequest,
	source: string,
	longest = Math.max(request.width ?? 512, request.height ?? 512)
) {
	openSession({
		base_request: { ...request, ...pictureSize(width, height, longest) },
		init_image_base64: null,
		strength: null,
		source_image_base64: image,
		path: [],
		source
	});
}

/**
 * Zoom into the region: the region with some context, upscaled to the model's size, becomes
 * the picture being explored (branch it with the structure kept, then paste one back).
 */
export async function zoomIn(context = 0.5) {
	const s = explore.session;
	const start = explore.start;
	const mask = explore.mask;
	if (!s || !start) return;
	if (!mask) {
		explore.error = 'Mark the region to zoom into first.';
		return;
	}
	const size = Math.max(s.base_request.width ?? 512, s.base_request.height ?? 512);
	const res = await run('Zooming in…', () =>
		post<FixZoomResponse>('/lab/fix/zoom', {
			image_base64: start.image_base64,
			mask_base64: mask,
			context,
			size
		})
	);
	if (!res) return;
	const frame: ZoomFrame = {
		session: s,
		mask,
		step: explore.step,
		image: start.image_base64,
		box: res.box,
		factor: res.factor
	};
	const stack = [...explore.zooms, frame];
	const crop = `data:image/png;base64,${res.image_base64}`;
	openPicture(crop, res.width, res.height, s.base_request, `×${res.factor.toFixed(1)} zoom`);
	explore.zooms = stack;
	explore.mask = res.mask_base64;
	await loadImage();
}

/** Leave the zoom without pasting: back to the image it came from, as it was. */
export async function zoomBack() {
	const z = explore.zooms.at(-1);
	if (!z) return;
	explore.session = z.session;
	explore.zooms = explore.zooms.slice(0, -1);
	clearResults();
	explore.mask = z.mask;
	explore.step = z.step;
	await loadImage();
}

/**
 * Paste a branch of the zoomed crop back into the image it came from (downscaled, colour
 * matched, only the region changes). The result is saved and becomes the explored picture.
 */
export async function pasteBack(branch: ExploreBranch): Promise<FixPasteResponse | null> {
	const z = explore.zooms.at(-1);
	if (!z) return null;
	const res = await run('Pasting it back…', () =>
		post<FixPasteResponse>('/lab/fix/paste', {
			image_base64: z.image,
			patch_base64: branch.image_base64,
			box: z.box,
			mask_base64: z.mask,
			base_request: z.session.base_request,
			label: `×${z.factor.toFixed(1)} zoom · ${branch.label}`
		})
	);
	if (!res) return null;
	const stack = explore.zooms.slice(0, -1);
	const fixed = `data:image/png;base64,${res.image_base64}`;
	openPicture(
		fixed,
		res.width,
		res.height,
		z.session.base_request,
		`fixed · ${z.session.source}`,
		Math.max(res.width, res.height)
	);
	explore.zooms = stack;
	explore.mask = z.mask;
	explore.step = z.step;
	await loadImage();
	return res;
}

export type CameraMove = { move: 'pan'; dx: number; dy: number } | { move: 'out'; factor: number };

/**
 * The prompt for the new part of a pan or zoom out. The picture's own prompt asks for its
 * subject again (a portrait's asks for another face), so by default the new part gets a
 * prompt for the surroundings; or a vision model describes them; or the prompt stays.
 */
export type MovePrompt = 'scene' | 'describe' | 'keep';
export const OUTPAINT_PROMPT =
	'the surroundings of the scene, background and environment continuing naturally, ' +
	'same lighting, colours and style, detailed';
export const OUTPAINT_SUFFIX = 'continuing naturally, same lighting, colours and style';
export const OUTPAINT_NEGATIVE =
	'duplicate, second person, extra head, extra face, frame, border, text, watermark';

/** "a, b" + "b, c" -> "a, b, c" (words already there aren't added again) */
export function joinTerms(base: string | null | undefined, extra: string): string {
	const terms = (base ?? '')
		.split(',')
		.map((t) => t.trim())
		.filter(Boolean);
	for (const t of extra.split(',').map((x) => x.trim()))
		if (t && !terms.some((have) => have.toLowerCase() === t.toLowerCase())) terms.push(t);
	return terms.join(', ');
}

/** The prompt and negative prompt for the new part (null: keep the picture's). */
async function movePrompts(
	mode: MovePrompt,
	image: string,
	negative: string | null | undefined
): Promise<{ prompt: string; negative_prompt: string; note?: string } | null> {
	if (mode === 'keep') return null;
	const negative_prompt = joinTerms(negative, OUTPAINT_NEGATIVE);
	if (mode === 'describe') {
		try {
			const res = await post<{ text: string; model: string }>('/describe', {
				image_base64: image,
				style: 'scene',
				backend: describeSettings.backend,
				model: describeSettings.model
			});
			return { prompt: `${res.text.replace(/[.\s]+$/, '')}, ${OUTPAINT_SUFFIX}`, negative_prompt };
		} catch (e) {
			return {
				prompt: OUTPAINT_PROMPT,
				negative_prompt,
				note: `Describe didn't work (${apiErrorMessage(e)}): the surroundings prompt is used`
			};
		}
	}
	return { prompt: OUTPAINT_PROMPT, negative_prompt };
}

const ARROWS: Record<string, string> = { '1,0': '→', '-1,0': '←', '0,1': '↓', '0,-1': '↑' };

/**
 * Pan or zoom out: the new view becomes the explored picture, with the new part (and a ring
 * along the seam) marked to generate, from `startAt` of the run (0 = from noise, free to
 * compose; later = the pre-filled continuation of the kept part sets the layout). Pans also
 * build a panorama.
 */
export async function cameraMove(
	m: CameraMove,
	startAt = 0.25,
	promptMode: MovePrompt = 'scene'
): Promise<boolean> {
	const s = explore.session;
	const start = explore.start;
	if (!s || !start) return false;
	const label = promptMode === 'describe' ? 'Describing the surroundings…' : 'Moving the view…';
	const done = await run(label, async () => {
		const [view, prompts] = await Promise.all([
			post<FixCanvasResponse>('/lab/fix/canvas', { image_base64: start.image_base64, ...m }),
			movePrompts(promptMode, start.image_base64, s.base_request.negative_prompt)
		]);
		return { view, prompts };
	});
	if (!done) return false;
	const res = done.view;
	if (done.prompts?.note) explore.error = done.prompts.note;
	const request = done.prompts
		? {
				...s.base_request,
				prompt: done.prompts.prompt,
				negative_prompt: done.prompts.negative_prompt
			}
		: s.base_request;
	let panorama: Panorama | null = null;
	if (m.move === 'pan') {
		try {
			panorama = await placeView(explore.panorama ?? emptyPanorama(), start.image_base64);
		} catch (e) {
			explore.error = apiErrorMessage(e);
		}
		if (panorama) {
			const [x0, y0, x1, y1] = res.known;
			panorama.fx += x0 === 0 ? res.width - x1 : -x0;
			panorama.fy += y0 === 0 ? res.height - y1 : -y0;
		}
	}
	const arrow = m.move === 'pan' ? (ARROWS[`${Math.sign(m.dx)},${Math.sign(m.dy)}`] ?? '↗') : '';
	const source = m.move === 'pan' ? `pan ${arrow}` : `zoom out ×${m.factor}`;
	const view = `data:image/png;base64,${res.image_base64}`;
	const longest = Math.max(res.width, res.height);
	openPicture(view, res.width, res.height, request, source, longest);
	explore.panorama = panorama;
	explore.mask = res.mask_base64;
	const ok = await loadImage();
	// branch where the kept part and the pre-fill already set the composition (0: free)
	const steps = explore.start?.steps ?? 1;
	explore.step = Math.min(steps - 1, Math.round(steps * startAt));
	return ok;
}

/**
 * Turn the view slightly (degrees; yaw + right, pitch + up) around the focal plane by depth:
 * the picture's own depth (a height map) or a depth model. What was hidden is pre-filled and
 * marked; branch or redraw it like a pan. The moved depth goes with the new view.
 */
export async function turnView(
	yaw: number,
	pitch: number,
	startAt = 0.25,
	depthModel: string | null = null
): Promise<boolean> {
	const s = explore.session;
	const start = explore.start;
	if (!s || !start) return false;
	const given = explore.depth;
	const res = await run('Turning the view…', () =>
		post<FixOrbitResponse>('/lab/fix/orbit', {
			image_base64: start.image_base64,
			yaw,
			pitch,
			depth_model: depthModel,
			...(given ? { depth_base64: given.image, depth_label: given.label } : {})
		})
	);
	if (!res) return false;
	const arrow = yaw ? (yaw > 0 ? '↷' : '↶') : pitch > 0 ? '⤒' : '⤓';
	const view = `data:image/png;base64,${res.image_base64}`;
	const longest = Math.max(res.width, res.height);
	openPicture(
		view,
		res.width,
		res.height,
		s.base_request,
		`turn ${arrow} ${Math.abs(yaw || pitch)}°`,
		longest
	);
	if (given)
		explore.depth = { image: `data:image/png;base64,${res.view_depth_base64}`, label: given.label };
	explore.mask = res.mask_base64;
	const ok = await loadImage();
	const steps = explore.start?.steps ?? 1;
	explore.step = Math.min(steps - 1, Math.round(steps * startAt));
	return ok;
}

/**
 * Seam repair for a seamless texture: shift it by half (on the axes it tiles) so its wrap
 * edges meet in the middle, marked to redraw; branch or redraw there, Continue, then shift
 * back. With the render's Tiling the branches stay seamless themselves.
 */
export async function shiftSeams(back = false): Promise<boolean> {
	const s = explore.session;
	const start = explore.start;
	if (!s || !start) return false;
	const t = back ? explore.seamShift : null;
	const tiling = s.base_request.tiling ?? 'none';
	const x = t ? t.x : tiling !== 'y';
	const y = t ? t.y : tiling !== 'x';
	const res = await run(back ? 'Shifting back…' : 'Shifting by half…', () =>
		post<FixRollResponse>('/lab/fix/roll', { image_base64: start.image_base64, x, y, mark: !back })
	);
	if (!res) return false;
	const view = `data:image/png;base64,${res.image_base64}`;
	const longest = Math.max(res.width, res.height);
	const source = back ? `seams back · ${s.source}` : `seams in the middle · ${s.source}`;
	openPicture(view, res.width, res.height, s.base_request, source, longest);
	explore.seamShift = back ? null : { x, y, seams: res.seams };
	explore.mask = res.mask_base64;
	const ok = await loadImage();
	if (!back) {
		const steps = explore.start?.steps ?? 1;
		explore.step = Math.min(steps - 1, Math.round(steps * 0.45)); // keep the layout, new detail
	}
	return ok;
}

/** The panorama with the current view placed (PNG data URL). */
export async function panoramaNow(): Promise<string | null> {
	const p = explore.panorama;
	const start = explore.start;
	if (!p || !start) return null;
	return (await placeView(p, start.image_base64)).image;
}

/**
 * Refocus: a lens blur by depth around the marked region's depth (or the region itself
 * without a depth model). The result becomes the explored picture, with the part that came
 * into focus marked (deblur it), and the revealed background ready to mark.
 */
export async function refocusImage(o: {
	aperture: number;
	depthOfField: number;
	useDepth: boolean;
	/** an installed depth model (null: the setting, else the first installed) */
	depthModel?: string | null;
	/** the picture's own depth (explore.depth) instead of a model, when it has one */
	useGiven?: boolean;
}): Promise<RefocusResponse | null> {
	const s = explore.session;
	const start = explore.start;
	if (!s || !start) return null;
	const given = o.useGiven === false ? null : explore.depth;
	const res = await run('Refocusing…', () =>
		post<RefocusResponse>('/lab/fix/refocus', {
			image_base64: start.image_base64,
			mask_base64: explore.mask,
			aperture: o.aperture,
			depth_of_field: o.depthOfField,
			use_depth: o.useDepth,
			depth_model: o.depthModel ?? null,
			...(given ? { depth_base64: given.image, depth_label: given.label } : {})
		})
	);
	if (!res) return null;
	const view = `data:image/png;base64,${res.image_base64}`;
	const longest = Math.max(res.width, res.height);
	const kept = explore.depth;
	openPicture(view, res.width, res.height, s.base_request, `refocus · ${s.source}`, longest);
	explore.depth = kept; // the same view: its depth still fits
	explore.refocused = res;
	explore.mask = res.in_focus_mask_base64;
	await loadImage();
	return res;
}

export interface RedrawOptions {
	model: RedrawModel;
	mode: 'auto' | 'inpaint' | 'edit';
	candidates: number;
	strength: number;
	/** inpaint: what the region shows (empty: the picture's prompt); edit: the instruction */
	prompt: string;
	steps: number | null;
	/** longer side to redraw at; null = the model's size */
	size: number | null;
}

/** Redraw the marked region with another model (an inpainting or edit model): the
 * candidates come back as branches (Paste back, Continue from here, ★ best work as usual). */
export async function redrawRegion(o: RedrawOptions) {
	const s = explore.session;
	const start = explore.start;
	if (!s || !start) return;
	if (!explore.mask) {
		explore.error = 'Mark the region to redraw first (after a pan or zoom out it is marked).';
		return;
	}
	const mode = o.mode === 'auto' ? o.model.engine : o.mode;
	const prompt = o.prompt.trim() || (mode === 'edit' ? '' : s.base_request.prompt);
	const res = await run(`Redrawing the region with ${o.model.model_id}…`, () =>
		post<ExploreBranchesResponse>('/lab/fix/redraw', {
			image_base64: start.image_base64,
			mask_base64: explore.mask,
			model_id: o.model.model_id,
			prompt,
			negative_prompt: s.base_request.negative_prompt ?? null,
			mode: o.mode,
			candidates: o.candidates,
			strength: o.strength,
			steps: o.steps,
			size: o.size
		})
	);
	if (res) explore.branches = res;
}

/** Find faces, eyes, hands, text (or any phrase) in the current image: regions to fix. */
export async function findRegions(targets: string[], threshold = 0.2) {
	const start = explore.start;
	if (!start || !targets.length) return;
	const res = await run('Finding regions…', () =>
		post<DetectResponse>('/lab/fix/detect', {
			image_base64: start.image_base64,
			targets,
			threshold
		})
	);
	if (res) explore.found = res;
	if (res && !res.regions.length) explore.error = `None found: ${targets.join(', ')}`;
}

/**
 * Auto fix: each region (the found ones, else the marked one) zoomed in, candidates
 * branched with the structure kept, the best by its fix score pasted back. The result
 * becomes the explored picture; explore.autofix says what was chosen.
 */
export async function autoFix(o: {
	candidates: number;
	regions?: { mask: string; label: string }[];
	redrawModel?: string | null;
}) {
	const s = explore.session;
	const start = explore.start;
	if (!s || !start) return;
	const regions = o.regions ?? (explore.mask ? [{ mask: explore.mask, label: 'marked' }] : []);
	if (!regions.length) {
		explore.error = 'Find regions or mark one first.';
		return;
	}
	const res = await run(`Fixing ${regions.length} region${regions.length > 1 ? 's' : ''}…`, () =>
		post<FixAutoResponse>('/lab/fix/auto', {
			base_request: s.base_request,
			image_base64: start.image_base64,
			regions: regions.map((r) => ({
				mask_base64: r.mask,
				label: r.label === 'marked' ? null : r.label
			})),
			candidates: o.candidates,
			redraw_model: o.redrawModel ?? null
		})
	);
	if (!res) return;
	const fixed = `data:image/png;base64,${res.image_base64}`;
	const longest = Math.max(res.width, res.height);
	openPicture(fixed, res.width, res.height, s.base_request, `auto fixed · ${s.source}`, longest);
	explore.autofix = res;
	await loadImage();
}

/** Rank branches as Auto fix does: more detail, the look kept, no seam (higher is better). */
export function fixScore(
	b: { sharpness?: number | null; seam?: number | null; change: number | null },
	maxChange: number
): number | null {
	if (b.sharpness === null || b.sharpness === undefined) return null;
	const gain = Math.log2(Math.min(Math.max(b.sharpness, 0.5), 3));
	const drift = maxChange > 0 && b.change !== null ? (b.change / maxChange) * 0.5 : 0;
	const edge = Math.max(0, (b.seam ?? 1) - 1.3);
	return gain - drift - edge;
}

/** Upscale the image by tiles: enlarged, each tile's detail redrawn at the model's size. */
export async function upscaleImage(factor: number, step: number, lockLow: number) {
	const s = explore.session;
	const start = explore.start;
	if (!s || !start) return;
	const res = await run(`Upscaling ×${factor} by tiles…`, () =>
		post<FixUpscaleResponse>('/lab/fix/upscale', {
			base_request: s.base_request,
			image_base64: start.image_base64,
			factor,
			step,
			lock_low: lockLow
		})
	);
	if (res) explore.upscaled = res;
}

/** Explore an upscaled image (at its own size). */
export async function exploreUpscaled() {
	const u = explore.upscaled;
	const s = explore.session;
	if (!u || !s) return;
	const image = `data:image/png;base64,${u.image_base64}`;
	const source = `×${(u.parameters.upscale as { factor?: number } | undefined)?.factor ?? 2} of ${s.source}`;
	openPicture(image, u.width, u.height, s.base_request, source, Math.max(u.width, u.height));
	await loadImage();
}

/** Word replaced in a prompt (whole word, case-insensitive, first occurrence). */
export function replaceWord(prompt: string, word: string, replacement: string): string {
	const re = new RegExp(
		`(^|[^\\w'-])${word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?![\\w'-])`,
		'i'
	);
	return prompt.replace(re, (_m, pre: string) => `${pre}${replacement}`);
}
