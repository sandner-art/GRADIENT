<!-- frontend/src/lib/components/lab/Explorer.svelte -->
<!-- Travel through the model, one region at a time: mark a region, see when it settles,
     find the words acting there, and branch it (new noise, other words, a prompt mix,
     LoRA weights) from a chosen step while the rest of the image stays. Every branch can
     be continued, so the path through the model grows step by step.
     `compact` is the version beside the render forms (no map section, fewer options). -->
<script lang="ts">
	import { persistPart } from '#lib/stores/persist.svelte.js';
	import { onMount } from 'svelte';
	import BranchViewer from './BranchViewer.svelte';
	import RegionCanvas from './RegionCanvas.svelte';
	import SettlingChart from './SettlingChart.svelte';
	import { get, post } from '#lib/apiClient.js';
	import {
		autoFix,
		backTo,
		cameraMove,
		type CameraMove,
		type MovePrompt,
		continueFrom,
		explore,
		exploreUpscaled,
		findRegions,
		fixScore,
		redrawRegion,
		shiftSeams,
		turnView,
		loadImage,
		measure,
		openSession,
		panoramaNow,
		pasteBack,
		refocusImage,
		renderBranches,
		replaceWord,
		setPicturePrompt,
		suggestWords,
		upscaleImage,
		zoomBack,
		zoomIn
	} from '#lib/lab/explore.svelte.js';
	import { baseProblem, baseRequest, lab } from '#lib/lab/labState.svelte.js';
	import * as ui from '#lib/lab/ui.js';
	import LabImage from './LabImage.svelte';
	import DescribeButton from '../shared/DescribeButton.svelte';
	import { downloadBase64, labFileName } from '#lib/labFiles.js';
	import { explorePicture, goTo, notify, useAsInitImage } from '#lib/stores/ui.svelte.js';
	import type { ExploreBranch, ExploreBranchSpec, LocalModel, RedrawModel } from '#lib/types.js';
	import { apiErrorMessage } from '#lib/utils/format.js';

	let { compact = false }: { compact?: boolean } = $props();

	let numSteps = $state(6);
	let perStep = $state(3);
	// svelte-ignore state_referenced_locally
	let variations = $state(compact ? 4 : 3); // a starting value only
	let featureModel = $state<string | null>(null);
	let visionModels = $state<string[]>([]);
	let method = $state<'auto' | 'attention' | 'ablation'>('auto');
	/** chosen alternatives per word */
	let picked = $state<Record<string, string[]>>({});
	/** alternatives added by hand or by the LLM, per word */
	let extra = $state<Record<string, string[]>>({});
	let typed = $state<Record<string, string>>({});
	let mixPrompt = $state('');
	let mixWeight = $state(0.5);
	let loraWeights = $state('');
	/** keep the region's coarse structure (latent pixels per block; 0 = off) */
	let lockLow = $state(0);
	let zoomContext = $state(0.5);
	/** region suggestions: what to look for, and how many candidates Auto fix tries per region */
	const FIND_TARGETS = ['faces', 'eyes', 'hands', 'text'];
	let findTargets = $state<string[]>(['faces', 'hands']);
	let findCustom = $state('');
	let fixCandidates = $state(4);
	/** indices of the found regions Auto fix should take (all by default) */
	let fixPicked = $state<number[]>([]);
	let panAmount = $state(0.25);
	/** spatial guidance (null = the render's own CFG) */
	let guidanceIn = $state<number | null>(null);
	let guidanceOut = $state<number | null>(null);
	let aperture = $state(12);
	let depthOfField = $state(0.08);
	let useDepth = $state(true);
	let depthModels = $state<string[]>([]);
	/** Refocus with the picture's own depth (a PBR height map) when it has one */
	let useGivenDepth = $state(true);
	/** another model draws the branches (inpainting, edit models); null = the Explorer's path */
	let redrawModels = $state<RedrawModel[]>([]);
	let redrawWith = $state<string | null>(null);
	let redrawMode = $state<'auto' | 'inpaint' | 'edit'>('auto');
	let redrawStrength = $state(1);
	let redrawPrompt = $state('');
	let redrawSteps = $state<number | null>(null);
	let redrawSize = $state<number | null>(null);
	const redrawer = $derived(redrawModels.find((m) => m.model_id === redrawWith) ?? null);
	/** the chosen mode if this model has it (a mode kept from another model falls back) */
	const redrawModeFor = $derived(
		redrawer &&
			((redrawMode === 'edit' && !redrawer.edit) || (redrawMode === 'inpaint' && !redrawer.inpaint))
			? 'auto'
			: redrawMode
	);
	const redrawEngine = $derived(
		redrawer ? (redrawModeFor === 'auto' ? redrawer.engine : redrawModeFor) : null
	);
	let depthModel = $state<string | null>(null);

	async function refocus() {
		const res = await refocusImage({
			aperture,
			depthOfField,
			useDepth,
			depthModel,
			useGiven: useGivenDepth
		});
		if (res?.in_focus_mask_base64) preset('deblur');
	}

	function markRefocus(which: 'focus' | 'revealed') {
		const r = explore.refocused;
		if (!r) return;
		if (which === 'focus') {
			explore.mask = r.in_focus_mask_base64;
			preset('deblur');
		} else {
			explore.mask = r.revealed_mask_base64;
			lockLow = 8; // keep the blurred colours, redraw what is behind
			explore.step = Math.min(Math.max(0, steps - 1), Math.round(steps * 0.35));
		}
	}

	/** where branches after a move start: [share of the run, structure kept] */
	const MOVE_STARTS: Record<string, [number, number, string]> = {
		anchored: [0.25, 16, 'anchored: from 25 %, broad layout kept'],
		close: [0.45, 8, 'close: from 45 %, shapes kept'],
		free: [0, 0, 'free: from noise, nothing kept']
	};
	let moveStart = $state('anchored');
	/** the prompt for the new part: surroundings (default), a vision model's, or the picture's */
	let movePrompt = $state<MovePrompt>('scene');

	let turnBy = $state(4);
	async function turn(yaw: number, pitch: number) {
		const [at, lock] = MOVE_STARTS[moveStart] ?? MOVE_STARTS.anchored;
		if (await turnView(yaw, pitch, at, useDepth ? depthModel : null)) {
			lockLow = lock;
			variations = Math.max(variations, 4);
		}
	}

	async function move(m: CameraMove) {
		const [at, lock] = MOVE_STARTS[moveStart] ?? MOVE_STARTS.anchored;
		if (await cameraMove(m, at, movePrompt)) {
			lockLow = lock;
			variations = Math.max(variations, 4);
		}
	}

	/** Download an image the Explorer shows (PNG; renders carry their settings). */
	function saveImage(b64: string, map: string, item?: string | null) {
		downloadBase64(
			b64,
			labFileName({ tool: 'explore', map, item, seed: start?.seed, model: lab.base.model_id })
		);
	}

	async function savePanorama() {
		try {
			const url = await panoramaNow();
			if (url)
				downloadBase64(
					url.split(',', 2)[1],
					labFileName({ tool: 'explore', map: 'panorama', model: lab.base.model_id })
				);
		} catch (e) {
			notify(apiErrorMessage(e), 'error');
		}
	}
	let upscaleFactor = $state(2);
	let upscaleDetail = $state(0.55);

	/** Starting points: fix a detail (forms kept) or deblur (almost all kept, early step). */
	function preset(kind: 'detail' | 'deblur') {
		lockLow = kind === 'detail' ? 4 : 2;
		const at = kind === 'detail' ? 0.45 : 0.3;
		explore.step = Math.min(Math.max(0, steps - 1), Math.round(steps * at));
		variations = Math.max(variations, 4);
	}

	async function paste(b: ExploreBranch | undefined) {
		if (!b || busy) return;
		viewing = null;
		const res = await pasteBack(b);
		if (res) notify('Pasted back and saved to the gallery', 'success');
	}

	const sharpText = (v: number | null | undefined) =>
		v === null || v === undefined ? '' : `detail ×${v.toFixed(1)}`;
	const LOCKS: [number, string][] = [
		[0, 'off: anything can change'],
		[16, 'broad layout (~128 px)'],
		[8, 'shapes (~64 px)'],
		[4, 'forms (~32 px)'],
		[2, 'almost all (~16 px)']
	];
	let overlayChoice = $state<'none' | 'free' | 'measured' | 'word'>('none');
	let overlayWord = $state<string | null>(null);
	/** the branch viewer: null = closed, 0 = the explored image, i = branch i */
	let viewing = $state<number | null>(null);
	let llms = $state<string[]>([]);
	let asking = $state<string | null>(null);

	onMount(async () => {
		try {
			visionModels = (await get<LocalModel[]>('/models/local?type=vision')).map((m) => m.name);
		} catch {
			visionModels = [];
		}
		try {
			llms = await get<string[]>('/system/models/llm');
		} catch {
			llms = [];
		}
		try {
			redrawModels = (await get<RedrawModel[]>('/lab/redraw-models')).filter((m) => m.engine);
		} catch {
			redrawModels = [];
		}
		try {
			depthModels = await get<string[]>('/lab/depth-models');
		} catch {
			depthModels = [];
		}
	});

	const start = $derived(explore.start);
	const steps = $derived(start?.steps ?? 0);
	const session = $derived(explore.session);
	const hasLora = $derived(!!session?.base_request.loras?.length);
	const busy = $derived(lab.busy !== null);
	const zoom = $derived(explore.zooms.at(-1) ?? null);
	const zoomSize = $derived(
		Math.max(session?.base_request.width ?? 512, session?.base_request.height ?? 512)
	);

	async function beginFromLab() {
		const problem = baseProblem();
		if (problem) {
			explore.error = problem;
			return;
		}
		openSession({
			base_request: baseRequest(),
			init_image_base64: null,
			strength: null,
			path: [],
			source: 'the Lab settings'
		});
		picked = {};
		extra = {};
		await loadImage();
	}

	async function pickPicture(e: Event) {
		const input = e.currentTarget as HTMLInputElement;
		const file = input.files?.[0];
		input.value = '';
		if (!file) return;
		const url = URL.createObjectURL(file);
		picked = {};
		extra = {};
		await explorePicture(url, file.name);
		URL.revokeObjectURL(url);
	}

	/** expected change at a step, interpolated from the measured map */
	function expectedAt(step: number): number | null {
		const pts = explore.map?.points;
		if (!pts?.length) return null;
		for (let i = 0; i < pts.length - 1; i++) {
			const a = pts[i];
			const b = pts[i + 1];
			if (step >= a.step && step <= b.step)
				return a.change + ((b.change - a.change) * (step - a.step)) / Math.max(1, b.step - a.step);
		}
		return step <= pts[0].step ? pts[0].change : pts[pts.length - 1].change;
	}

	const nearestFrame = $derived.by(() => {
		const frames = start?.frames ?? [];
		let best = frames[0];
		for (const f of frames) if (f.step <= explore.step) best = f;
		return best ?? null;
	});
	const nearestPoint = $derived.by(() => {
		const pts = explore.map?.points ?? [];
		let best = pts[0];
		for (const p of pts)
			if (Math.abs(p.step - explore.step) < Math.abs(best.step - explore.step)) best = p;
		return best ?? null;
	});

	const overlaySrc = $derived.by(() => {
		if (overlayChoice === 'free' && nearestFrame) return ui.img(nearestFrame.still_changing_base64);
		if (overlayChoice === 'measured' && nearestPoint) return ui.img(nearestPoint.heatmap_base64);
		if (overlayChoice === 'word' && overlayWord) {
			const w = explore.tokens?.words.find((t) => t.word === overlayWord);
			if (w?.overlay_base64) return ui.img(w.overlay_base64);
		}
		return null;
	});

	const alternativesFor = (word: string, base: string[]) => [
		...new Set([...base, ...(extra[word] ?? [])])
	];

	function toggle(word: string, alt: string) {
		const cur = picked[word] ?? [];
		picked[word] = cur.includes(alt) ? cur.filter((a) => a !== alt) : [...cur, alt];
	}

	function addTyped(word: string) {
		const value = (typed[word] ?? '').trim();
		if (!value) return;
		extra[word] = [...new Set([...(extra[word] ?? []), value])];
		toggle(word, value);
		typed[word] = '';
	}

	async function askLlm(word: string) {
		if (!llms.length || !start) return;
		asking = word;
		try {
			const res = await post<{ choices: { message: { content: string } }[] }>(
				'/llm/chat/completions',
				{
					llm_config: { model_id: llms[0] },
					messages: [
						{
							role: 'system',
							content:
								'You suggest single words or short phrases for image prompts. Answer with a comma-separated list only.'
						},
						{
							role: 'user',
							content: `Prompt: "${start.prompt}". Give 6 visually different alternatives for "${word}" that fit the prompt.`
						}
					],
					generation_params: { max_tokens: 80, temperature: 0.8 },
					stream: false
				}
			);
			const text = res.choices?.[0]?.message?.content ?? '';
			const words = text
				.split(/[,\n]/)
				.map((s) => s.replace(/^[\s\d.\-*"']+|["'.\s]+$/g, '').trim())
				.filter((s) => s && s.length < 40 && s.toLowerCase() !== word.toLowerCase())
				.slice(0, 6);
			if (!words.length) notify('The LLM gave no usable words', 'info');
			extra[word] = [...new Set([...(extra[word] ?? []), ...words])];
		} catch (e) {
			notify(`LLM: ${apiErrorMessage(e)}`, 'error');
		} finally {
			asking = null;
		}
	}

	const loraList = $derived(
		loraWeights
			.split(/[,\s]+/)
			.filter(Boolean)
			.map(Number)
			.filter((v) => Number.isFinite(v))
	);

	const specs = $derived.by((): ExploreBranchSpec[] => {
		const out: ExploreBranchSpec[] = [];
		for (let i = 0; i < variations; i++) out.push({ kind: 'seed' });
		const prompt = start?.prompt ?? '';
		for (const [word, alts] of Object.entries(picked))
			for (const alt of alts)
				out.push({
					kind: 'prompt',
					prompt: replaceWord(prompt, word, alt),
					label: `${word} → ${alt}`
				});
		if (mixPrompt.trim())
			out.push({ kind: 'mix', mix_prompt: mixPrompt.trim(), mix_weight: mixWeight });
		if (hasLora) for (const w of loraList) out.push({ kind: 'lora', lora_weight: w });
		return out;
	});

	async function branch() {
		if (redrawer) {
			viewing = null;
			await redrawRegion({
				model: redrawer,
				mode: redrawModeFor,
				candidates: Math.min(8, Math.max(1, variations)),
				strength: redrawStrength,
				prompt: redrawPrompt,
				steps: redrawSteps,
				size: redrawSize
			});
			if (explore.branches?.branches.length) viewing = 1;
			return;
		}
		if (specs.length > 12) {
			explore.error = `At most 12 branches at once (${specs.length} chosen).`;
			return;
		}
		viewing = null;
		await renderBranches(specs, featureModel, {
			lockLow: lockLow || null,
			guidanceInside: guidanceIn,
			guidanceOutside: guidanceOut
		});
		if (explore.branches?.branches.length) viewing = 1; // step through them with ← →
	}

	async function useAsInput(b: ExploreBranch) {
		await useAsInitImage(ui.png(b.image_base64), b.parameters);
	}

	const viewerItems = $derived(
		explore.branches
			? [
					{
						label: 'This image',
						src: ui.png(explore.branches.reference_image_base64),
						change: null
					},
					...explore.branches.branches.map((b) => ({
						label: b.label,
						src: ui.png(b.image_base64),
						change: b.change
					}))
				]
			: []
	);
	const branchAt = (i: number) => explore.branches?.branches[i - 1];

	const regionText = $derived(explore.mask ? 'in the marked region' : 'whole image');
	const changeText = (v: number | null) => (v === null ? '' : v.toFixed(3));
	const maxChange = $derived(
		Math.max(1e-9, ...(explore.branches?.branches.map((b) => b.change ?? 0) ?? [0]))
	);
	/** the branch Auto fix would choose: more detail, the look kept, no seam (needs 2+ scored) */
	const bestBranch = $derived.by(() => {
		const scores = (explore.branches?.branches ?? []).map((b) => fixScore(b, maxChange));
		if (scores.filter((v) => v !== null).length < 2) return -1;
		let best = -1;
		scores.forEach((v, i) => {
			if (v !== null && (best < 0 || v > (scores[best] ?? -Infinity))) best = i;
		});
		return best;
	});
	const findList = () => [
		...findTargets,
		...findCustom
			.split(',')
			.map((t) => t.trim())
			.filter(Boolean)
	];
	const toggleTarget = (t: string) =>
		(findTargets = findTargets.includes(t)
			? findTargets.filter((x) => x !== t)
			: [...findTargets, t]);
	const pickedCount = $derived(
		fixPicked.filter((i) => i < (explore.found?.regions.length ?? 0)).length
	);
	async function find() {
		await findRegions(findList());
		fixPicked = explore.found?.regions.map((_, i) => i) ?? [];
	}
	function fixFound() {
		const regions = (explore.found?.regions ?? [])
			.filter((r, i) => fixPicked.includes(i) && r.mask_base64)
			.map((r) => ({ mask: r.mask_base64 as string, label: r.label }));
		return autoFix({
			candidates: fixCandidates,
			regions: regions.length ? regions : undefined,
			redrawModel: redrawWith
		});
	}

	// the Explorer's own settings stay across restarts (its place is kept with the session)
	// svelte-ignore state_referenced_locally
	persistPart(
		compact ? 'explorer.compact' : 'explorer',
		() => ({
			numSteps,
			perStep,
			variations,
			featureModel,
			method,
			mixWeight,
			loraWeights,
			lockLow,
			zoomContext,
			findTargets,
			findCustom,
			fixCandidates,
			redrawWith,
			redrawMode,
			redrawStrength,
			panAmount,
			moveStart,
			movePrompt,
			upscaleFactor,
			upscaleDetail,
			aperture,
			depthOfField,
			useDepth,
			depthModel,
			guidanceIn,
			guidanceOut
		}),
		(v) => {
			const s = v as Record<string, unknown> | null;
			if (!s) return;
			const num = (k: string, set: (n: number) => void) => {
				if (typeof s[k] === 'number') set(s[k] as number);
			};
			num('numSteps', (n) => (numSteps = n));
			num('perStep', (n) => (perStep = n));
			num('variations', (n) => (variations = n));
			num('mixWeight', (n) => (mixWeight = n));
			num('lockLow', (n) => (lockLow = n));
			num('zoomContext', (n) => (zoomContext = n));
			num('fixCandidates', (n) => (fixCandidates = n));
			num('redrawStrength', (n) => (redrawStrength = n));
			if (typeof s.redrawWith === 'string' || s.redrawWith === null)
				redrawWith = s.redrawWith as string | null;
			if (s.redrawMode === 'auto' || s.redrawMode === 'inpaint' || s.redrawMode === 'edit')
				redrawMode = s.redrawMode;
			if (Array.isArray(s.findTargets))
				findTargets = s.findTargets.filter((t): t is string => typeof t === 'string');
			if (typeof s.findCustom === 'string') findCustom = s.findCustom;
			num('panAmount', (n) => (panAmount = n));
			num('upscaleFactor', (n) => (upscaleFactor = n));
			num('upscaleDetail', (n) => (upscaleDetail = n));
			num('aperture', (n) => (aperture = n));
			num('depthOfField', (n) => (depthOfField = n));
			if (typeof s.featureModel === 'string' || s.featureModel === null)
				featureModel = s.featureModel as string | null;
			if (s.method === 'auto' || s.method === 'attention' || s.method === 'ablation')
				method = s.method;
			if (typeof s.loraWeights === 'string') loraWeights = s.loraWeights;
			if (typeof s.moveStart === 'string' && s.moveStart in MOVE_STARTS) moveStart = s.moveStart;
			if (s.movePrompt === 'scene' || s.movePrompt === 'describe' || s.movePrompt === 'keep')
				movePrompt = s.movePrompt;
			if (typeof s.useDepth === 'boolean') useDepth = s.useDepth;
			if (typeof s.depthModel === 'string' || s.depthModel === null)
				depthModel = s.depthModel as string | null;
			if (typeof s.guidanceIn === 'number' || s.guidanceIn === null)
				guidanceIn = s.guidanceIn as number | null;
			if (typeof s.guidanceOut === 'number' || s.guidanceOut === null)
				guidanceOut = s.guidanceOut as number | null;
		}
	);
</script>

<div class="space-y-4">
	{#if !compact}
		<div class={ui.card}>
			<h2 class={ui.heading}>Explorer</h2>
			<p class="{ui.muted} mt-1">
				Mark a region and travel through the model there: see at which step it settles, which words
				act on it, and branch it from any step (new noise, other words, a prompt mix, LoRA weights)
				while the rest of the image stays. Continue from any branch to go further.
			</p>
			<div class="mt-3 flex flex-wrap items-center gap-2">
				<button type="button" class={ui.primaryButton} disabled={busy} onclick={beginFromLab}
					>{session ? 'Start again from the Lab settings' : 'Explore the Lab settings'}</button
				>
				<label
					class="{ui.secondaryButton} cursor-pointer"
					class:pointer-events-none={busy}
					class:opacity-50={busy}
					title="Any image: its steps are made from it, so every pixel outside the region stays"
					>Explore a picture…<input
						type="file"
						accept="image/*"
						class="sr-only"
						disabled={busy}
						onchange={pickPicture}
					/></label
				>
				<span class={ui.help}>…or right-click any image → Explore, or drop one on the app.</span>
			</div>
		</div>
	{/if}

	{#if explore.error}<div class={ui.errorBox} role="alert">{explore.error}</div>{/if}

	{#if session && !start && !busy}
		<div class={ui.card}>
			<p class={ui.muted}>
				Exploring {session.source}{session.path.length
					? ` · ${session.path.length} branch${session.path.length > 1 ? 'es' : ''} along its path`
					: ''}{explore.zooms.length ? ' · zoomed in' : ''}.
			</p>
			<button type="button" class="{ui.primaryButton} mt-2" onclick={() => loadImage()}
				>{session.source_image_base64 ? 'Resume' : 'Resume (renders it again)'}</button
			>
		</div>
	{/if}

	{#if start && session}
		<div class="{ui.card} space-y-3 {compact ? '!p-3' : ''}">
			{#if zoom}
				<div class="{ui.noteBox} flex flex-wrap items-center gap-2 text-xs" role="status">
					<span class="min-w-0 flex-1"
						>Zoomed ×{zoom.factor.toFixed(1)} into {zoom.session.source}. Branch the region (preset
						<b>Fix detail</b>), compare, then <b>Paste back</b> the best branch.</span
					>
					<button type="button" class={ui.secondaryButton} disabled={busy} onclick={zoomBack}
						>Back without pasting</button
					>
				</div>
			{/if}
			<nav class="flex flex-wrap items-center gap-1 text-xs" aria-label="Path through the model">
				<button
					type="button"
					class="rounded px-1.5 py-0.5 hover:bg-gray-100 dark:hover:bg-gray-700"
					class:font-semibold={session.path.length === 0}
					disabled={busy}
					onclick={() => backTo(0)}>{session.source}</button
				>
				{#each session.path as op, i (i)}
					<span class="text-gray-400">›</span>
					<button
						type="button"
						class="rounded px-1.5 py-0.5 hover:bg-gray-100 dark:hover:bg-gray-700"
						class:font-semibold={i === session.path.length - 1}
						title="Branched at step {op.step}"
						disabled={busy}
						onclick={() => backTo(i + 1)}>{op.label ?? op.kind}</button
					>
				{/each}
			</nav>

			<RegionCanvas
				src={ui.png(start.image_base64)}
				mask={explore.mask}
				overlay={overlaySrc}
				{compact}
				onchange={(m) => (explore.mask = m)}
			/>

			<div class="flex flex-wrap items-center gap-3 text-xs">
				<button
					type="button"
					class="text-indigo-600 hover:underline dark:text-indigo-400"
					title="Download this image (PNG)"
					onclick={() => saveImage(start.image_base64, 'image', session.source)}
					>↓ Save this image</button
				>
				<label class="flex items-center gap-1 text-gray-600 dark:text-gray-300"
					>Overlay
					<select class={ui.sized(ui.smallInput, 'w-44')} bind:value={overlayChoice}>
						<option value="none">none</option>
						<option value="free" disabled={!start.frames.length}
							>still changing (free estimate)</option
						>
						<option value="measured" disabled={!explore.map}>measured change</option>
						<option value="word" disabled={!explore.tokens}>a word's map</option>
					</select>
				</label>
				{#if overlayChoice === 'word' && explore.tokens}
					<select class={ui.sized(ui.smallInput, 'w-32')} bind:value={overlayWord}>
						{#each explore.tokens.words as w (w.word)}<option value={w.word}>{w.word}</option
							>{/each}
					</select>
				{/if}
				<span class="text-gray-500"
					>seed {start.seed} · {start.steps} steps · {start.scheduler}</span
				>
			</div>
			{#if start.note}<p class={ui.help}>{start.note}</p>{/if}
			{#if session.source_image_base64}
				<div class="flex items-end gap-2">
					<label class="block flex-1 text-xs text-gray-600 dark:text-gray-300"
						>Prompt for the new parts (describe the picture; changing it starts again from the
						picture)
						<input
							class={ui.smallInput}
							value={session.base_request.prompt}
							disabled={busy}
							onchange={(e) => setPicturePrompt((e.currentTarget as HTMLInputElement).value)}
						/>
					</label>
					<DescribeButton
						disabled={busy}
						image={() => session.source_image_base64 ?? start.image_base64}
						ondescribed={(text) => setPicturePrompt(text)}
					/>
				</div>
				<p class={ui.help}>
					A picture: its steps are made from it, not rendered, so branches keep every pixel outside
					the region.
				</p>
			{/if}

			{#if !compact && start.frames.length && !session.source_image_base64}
				<div>
					<p class="mb-1 text-xs font-medium text-gray-600 dark:text-gray-300">
						How it formed: what the model predicted at each step (click to branch from there)
					</p>
					<div class="flex gap-1 overflow-x-auto pb-1">
						{#each start.frames as f (f.step)}
							<button
								type="button"
								class="shrink-0 rounded border-2 text-center text-[10px] text-gray-500"
								class:border-indigo-500={nearestFrame?.step === f.step}
								class:border-transparent={nearestFrame?.step !== f.step}
								onclick={() => (explore.step = f.step)}
							>
								<img
									src={ui.img(f.image_base64)}
									alt="Prediction at step {f.step}"
									class="h-20 w-20 rounded object-cover"
								/>
								step {f.step} · {Math.round(f.still_changing * 100)}%
							</button>
						{/each}
					</div>
				</div>
				{#if start.settle_overlay_base64}
					<details class="mt-1">
						<summary class="cursor-pointer text-xs text-gray-600 dark:text-gray-300"
							>When each place settled{start.settle_median !== null &&
							start.settle_median !== undefined
								? ` (half the image by step ${start.settle_median})`
								: ''}</summary
						>
						<LabImage
							b64={start.settle_overlay_base64}
							alt="Settle-time map: dark settled early, bright late"
							wrap="mt-1 inline-block max-w-xs"
							class="h-auto w-full rounded"
							file={{
								tool: 'explore',
								map: 'settle-time',
								seed: start.seed,
								model: lab.base.model_id
							}}
						/>
						<p class={ui.help}>Dark: settled early · bright: still changing late.</p>
					</details>
				{/if}
			{/if}
		</div>

		{#if !compact}
			<div class="{ui.card} space-y-3">
				<h3 class="font-semibold">1 · Where can it move?</h3>
				<p class={ui.help}>
					Branches the region with new noise at several steps and measures how much it changes (DINO
					features, or pixels without a vision model). Early steps change everything, late ones only
					details; the curve shows when this region settles.
				</p>
				<div class="flex flex-wrap items-end gap-3">
					<label class="text-xs"
						>Steps to test <input
							type="number"
							min="2"
							max="12"
							class={ui.sized(ui.smallInput, 'w-16')}
							bind:value={numSteps}
						/></label
					>
					<label class="text-xs"
						>Branches per step <input
							type="number"
							min="1"
							max="8"
							class={ui.sized(ui.smallInput, 'w-16')}
							bind:value={perStep}
						/></label
					>
					<label class="text-xs"
						>Vision model
						<select class={ui.sized(ui.smallInput, 'w-48')} bind:value={featureModel}>
							<option value={null}>Automatic (DINOv3, else DINOv2)</option>
							{#each visionModels as m (m)}<option value={m}>{m}</option>{/each}
						</select>
					</label>
					<button
						type="button"
						class={ui.secondaryButton}
						disabled={busy}
						onclick={() => measure(numSteps, perStep, featureModel)}
						>Measure ({numSteps * perStep} partial renders)</button
					>
				</div>
				{#if explore.map}
					<p class="text-sm">{explore.map.summary}</p>
					{#if explore.map.feature_note}<p class={ui.help}>{explore.map.feature_note}</p>{/if}
					<SettlingChart
						points={explore.map.points}
						{steps}
						window={explore.map.window}
						selected={explore.step}
						onpick={(s) => (explore.step = s)}
					/>
					<div class="flex flex-wrap gap-2">
						{#each [['big', 'Big changes'], ['variations', 'Variations'], ['details', 'Details']] as [key, text] (key)}
							{@const s = explore.map.suggested[key as 'big' | 'variations' | 'details']}
							<button type="button" class={ui.secondaryButton} onclick={() => (explore.step = s)}
								>{text}: step {s}</button
							>
						{/each}
					</div>
					<details>
						<summary class="cursor-pointer text-xs text-gray-500">Branches per step</summary>
						<LabImage
							b64={explore.map.image_base64}
							alt="One row per step: the branches"
							wrap="mt-2 inline-block max-w-full"
							class="max-w-full rounded"
							file={{
								tool: 'explore',
								map: 'branches-per-step',
								seed: start?.seed,
								model: lab.base.model_id
							}}
						/>
					</details>
				{/if}
			</div>
		{/if}

		<div class="{ui.card} space-y-3 {compact ? '!p-3' : ''}">
			<div class="flex flex-wrap items-center justify-between gap-2">
				<h3 class="font-semibold">{compact ? 'Words acting here' : '2 · What drives it?'}</h3>
				<div class="flex items-center gap-2">
					{#if !compact}
						<select
							class={ui.sized(ui.smallInput, 'w-40')}
							bind:value={method}
							title="attention: one render; ablation: one render per word (any model)"
						>
							<option value="auto">Automatic</option>
							<option value="attention">Attention (1 render)</option>
							<option value="ablation">Ablation (1 per word)</option>
						</select>
					{/if}
					<button
						type="button"
						class={ui.secondaryButton}
						disabled={busy}
						onclick={() => suggestWords(method)}>Suggest words</button
					>
				</div>
			</div>
			{#if explore.tokens}
				{#if explore.tokens.note}<p class={ui.help}>{explore.tokens.note}</p>{/if}
				<ul class="space-y-2">
					{#each explore.tokens.words as w (w.word)}
						<li class="rounded border border-gray-200 p-2 dark:border-gray-700">
							<div class="flex items-center gap-2 text-sm">
								<span class="w-28 truncate font-medium" title={w.word}>{w.word}</span>
								<span
									class="h-2 flex-1 rounded bg-gray-100 dark:bg-gray-700"
									title="How much it acts in the region"
								>
									<span
										class="block h-2 rounded bg-indigo-500"
										style:width="{Math.round(w.score * 100)}%"
									></span>
								</span>
								<span
									class="w-24 text-right text-xs text-gray-500"
									title="1 = evenly spread; higher = concentrated in the region"
									>{w.lift.toFixed(1)}× here</span
								>
							</div>
							<div class="mt-1.5 flex flex-wrap items-center gap-1">
								{#each alternativesFor(w.word, w.alternatives) as alt (alt)}
									{@const on = (picked[w.word] ?? []).includes(alt)}
									<button
										type="button"
										class="rounded-full border px-2 py-0.5 text-xs"
										class:border-indigo-500={on}
										class:bg-indigo-600={on}
										class:text-white={on}
										class:border-gray-300={!on}
										class:dark:border-gray-600={!on}
										aria-pressed={on}
										onclick={() => toggle(w.word, alt)}>{alt}</button
									>
								{/each}
								<input
									class={ui.sized(ui.smallInput, 'w-28')}
									placeholder="other…"
									aria-label="Another word instead of {w.word}"
									bind:value={typed[w.word]}
									onkeydown={(e) => e.key === 'Enter' && addTyped(w.word)}
								/>
								{#if llms.length}
									<button
										type="button"
										class="text-xs text-indigo-600 hover:underline disabled:opacity-50 dark:text-indigo-400"
										disabled={asking !== null}
										onclick={() => askLlm(w.word)}
										>{asking === w.word ? 'asking…' : 'ask the LLM'}</button
									>
								{/if}
							</div>
						</li>
					{/each}
				</ul>
				<p class={ui.help}>
					Picked words become branches: the same noise, only the word differs. Alternatives come
					from the text encoder's vocabulary{llms.length ? ' or the LLM' : ''}.
				</p>
			{:else}
				<p class={ui.help}>
					Ranks the prompt's words by how much they act in the region (attention maps; ablation for
					models without them) and suggests other words for each.
				</p>
			{/if}
		</div>

		<div class="{ui.card} space-y-3 {compact ? '!p-3' : ''}">
			<div class="flex flex-wrap items-center justify-between gap-2">
				<h3 class="font-semibold">{compact ? 'Branch' : '3 · Branch'}</h3>
				<div class="flex items-center gap-1 text-xs">
					<span class="text-gray-500">Presets</span>
					<button
						type="button"
						class="rounded-full border border-gray-300 px-2 py-0.5 hover:bg-gray-100 dark:border-gray-600 dark:hover:bg-gray-700"
						title="New detail in the region's forms: keeps shapes of about 32 px, from 45 % of the run"
						onclick={() => preset('detail')}>Fix detail</button
					>
					<button
						type="button"
						class="rounded-full border border-gray-300 px-2 py-0.5 hover:bg-gray-100 dark:border-gray-600 dark:hover:bg-gray-700"
						title="Sharp detail for a blurry region: keeps everything coarser than about 16 px, from 30 % of the run"
						onclick={() => preset('deblur')}>Deblur</button
					>
				</div>
			</div>
			{#if !compact && redrawModels.length}
				<div class="flex flex-wrap items-end gap-3">
					<label
						class="text-xs"
						title="An inpainting model (FLUX.1 Fill, SD/SDXL inpainting) or an edit model (Kontext, Qwen-Image-Edit, FLUX.2) draws the marked region instead of this model's path: better for pans, zoom outs and fixes"
						>Drawn by
						<select class={ui.sized(ui.smallInput, 'w-72')} bind:value={redrawWith}>
							<option value={null}>this model's path (Explorer)</option>
							{#each redrawModels as m (m.model_id)}
								<option value={m.model_id}>{m.model_id} — {m.note}</option>
							{/each}
						</select>
					</label>
					{#if redrawer}
						{#if redrawer.inpaint && redrawer.edit}
							<label class="text-xs"
								>Redraw
								<select class={ui.sized(ui.smallInput, 'w-44')} bind:value={redrawMode}>
									<option value="auto">the region (inpaint)</option>
									<option value="edit">the picture, keep the region</option>
								</select>
							</label>
						{/if}
						{#if redrawEngine === 'inpaint'}
							<label class="text-xs"
								>New
								<select class={ui.sized(ui.smallInput, 'w-36')} bind:value={redrawStrength}>
									<option value={1}>all (outpaint)</option>
									<option value={0.85}>mostly</option>
									<option value={0.6}>keep the look</option>
									<option value={0.4}>subtle</option>
								</select>
							</label>
						{/if}
						<label class="text-xs"
							>Steps
							<input
								type="number"
								min="1"
								max="150"
								placeholder="model's"
								class={ui.sized(ui.smallInput, 'w-20')}
								bind:value={redrawSteps}
							/>
						</label>
						<label
							class="text-xs"
							title="The longer side the model draws at (the result is fitted back): smaller is faster"
							>Size
							<input
								type="number"
								min="64"
								max="2048"
								step="64"
								placeholder="model's"
								class={ui.sized(ui.smallInput, 'w-24')}
								bind:value={redrawSize}
							/>
						</label>
					{/if}
				</div>
				{#if redrawer}
					<label class="block text-xs"
						>{redrawEngine === 'edit' ? 'Instruction' : 'Prompt for the region'}
						<input
							class={ui.smallInput}
							placeholder={redrawEngine === 'edit'
								? 'e.g. extend the meadow to the left; sharpen the eyes (empty: natural detail, keep the rest)'
								: "empty: the picture's prompt"}
							bind:value={redrawPrompt}
						/>
					</label>
				{/if}
			{/if}
			<div class:hidden={!!redrawer}>
				<label
					class="flex items-center justify-between text-xs text-gray-600 dark:text-gray-300"
					for="explore_step"
					><span>Branch from step <b>{explore.step}</b> of {steps}</span>
					<span class="text-gray-500"
						>{expectedAt(explore.step) !== null
							? `expected change ≈ ${(expectedAt(explore.step) as number).toFixed(2)}`
							: 'earlier = bigger changes, later = details'}</span
					></label
				>
				<input
					id="explore_step"
					type="range"
					min="0"
					max={Math.max(0, steps - 1)}
					bind:value={explore.step}
					class="w-full"
				/>
			</div>
			<div class="grid grid-cols-1 gap-3 sm:grid-cols-2">
				<label class="text-xs"
					>{redrawer ? 'Candidates' : 'New noise (variations)'}
					<input type="number" min="0" max="12" class={ui.smallInput} bind:value={variations} />
				</label>
				{#if !compact && !redrawer}
					<label class="text-xs"
						>Mix in a prompt (embedding average)
						<div class="flex gap-2">
							<input
								class={ui.smallInput}
								placeholder="e.g. made of glass"
								bind:value={mixPrompt}
							/>
							<input
								type="number"
								min="0"
								max="1"
								step="0.1"
								class={ui.sized(ui.smallInput, 'w-16')}
								bind:value={mixWeight}
								title="weight"
							/>
						</div>
					</label>
				{/if}
				<label
					class="text-xs"
					class:hidden={!!redrawer}
					title="Branches keep the coarse structure of the region and get new detail: for fixing details, deblurring, or variations that keep the layout"
					>Keep the region's structure
					<select class={ui.smallInput} bind:value={lockLow}>
						{#each LOCKS as [v, text] (v)}<option value={v}>{text}</option>{/each}
					</select>
				</label>
				{#if !compact && !redrawer}
					<div
						class="text-xs"
						title="Stronger guidance inside the region sharpens it and makes it follow the prompt; weaker outside lets the rest relax (models with CFG: SD 1.x, SDXL, SD 3.x, FLUX.3 base, Qwen-Image)"
					>
						<span class="text-gray-600 dark:text-gray-300"
							>Guidance in the region / outside (empty: the render's)</span
						>
						<div class="mt-0.5 flex gap-2">
							<input
								type="number"
								min="0"
								max="30"
								step="0.5"
								placeholder="inside"
								aria-label="Guidance inside the region"
								class={ui.sized(ui.smallInput, 'w-24')}
								bind:value={guidanceIn}
							/>
							<input
								type="number"
								min="0"
								max="30"
								step="0.5"
								placeholder="outside"
								aria-label="Guidance outside the region"
								class={ui.sized(ui.smallInput, 'w-24')}
								bind:value={guidanceOut}
							/>
						</div>
					</div>
				{/if}
				{#if hasLora && !compact && !redrawer}
					<label class="text-xs"
						>LoRA weights to try
						<input class={ui.smallInput} placeholder="e.g. 0, 0.5, 1.5" bind:value={loraWeights} />
					</label>
				{/if}
			</div>
			<div class="flex flex-wrap items-center justify-between gap-2">
				<span class={ui.help}
					>{#if redrawer}{Math.min(8, Math.max(1, variations))} candidates by {redrawer.model_id} · {explore.mask
							? 'in the marked region'
							: 'mark the region first'}{:else}{specs.length} branch{specs.length === 1 ? '' : 'es'} ·
						{regionText} · each renders steps {explore.step}–{steps - 1}{/if}</span
				>
				<div class="flex gap-2">
					{#if compact}
						<button type="button" class={ui.secondaryButton} onclick={() => goTo('lab')}
							>Open in Lab</button
						>
					{/if}
					<button
						type="button"
						class={ui.primaryButton}
						disabled={busy || (redrawer ? !explore.mask : !specs.length)}
						onclick={branch}>{redrawer ? 'Redraw' : 'Render branches'}</button
					>
				</div>
			</div>
		</div>

		{#if explore.branches}
			<div class="{ui.card} space-y-2 {compact ? '!p-3' : ''}">
				<p class={ui.help}>
					From step {explore.branches.step} · change measured in the region ({explore.branches
						.metric === 'dino'
						? 'DINO features'
						: 'pixels'}) · saved to the gallery · {(explore.branches.performance_ms / 1000).toFixed(
						1
					)} s
				</p>
				{#if explore.branches.feature_note}<p class={ui.help}>
						{explore.branches.feature_note}
					</p>{/if}
				{#if viewing !== null}
					<BranchViewer
						items={viewerItems}
						bind:index={viewing}
						mask={explore.mask}
						onclose={() => (viewing = null)}
						oncontinue={(i) => {
							const b = branchAt(i);
							if (b && !busy) {
								viewing = null;
								void continueFrom(b);
							}
						}}
						onuse={(i) => {
							const b = branchAt(i);
							if (b) void useAsInput(b);
						}}
						onpaste={zoom ? (i) => void paste(branchAt(i)) : undefined}
						onsave={(i) => {
							const b = branchAt(i);
							const ref = explore.branches?.reference_image_base64;
							if (b) saveImage(b.image_base64, 'branch', b.label);
							else if (ref) saveImage(ref, 'image', session?.source);
						}}
					/>
				{:else}
					<button
						type="button"
						class="text-xs text-indigo-600 hover:underline dark:text-indigo-400"
						onclick={() => (viewing = 1)}
						>Compare in the viewer (← → to step through branches)</button
					>
					<div
						class="grid gap-2 {compact
							? 'grid-cols-2 sm:grid-cols-4'
							: 'grid-cols-2 md:grid-cols-3'}"
					>
						{#each explore.branches.branches as b, i (i)}
							<div class="rounded border border-gray-200 p-1.5 dark:border-gray-700">
								<button
									type="button"
									class="block w-full"
									onclick={() => (viewing = i + 1)}
									title="Open in the viewer (← → to step through, Space to compare)"
								>
									<img src={ui.png(b.image_base64)} alt={b.label} class="w-full rounded" />
								</button>
								<div class="mt-1 flex items-center gap-1 text-xs">
									<span class="flex-1 truncate font-medium" title={b.label}>{b.label}</span>
									{#if i === bestBranch}
										<span
											class="rounded bg-emerald-100 px-1 text-[11px] font-medium text-emerald-700 dark:bg-emerald-900 dark:text-emerald-300"
											title="Auto fix would choose it: the most new detail with the look kept and no seam"
											>★ best</span
										>
									{/if}
									{#if b.change !== null}
										<span
											class="h-1.5 w-10 rounded bg-gray-100 dark:bg-gray-700"
											title="Change in the region: {changeText(b.change)}"
										>
											<span
												class="block h-1.5 rounded bg-indigo-500"
												style:width="{Math.round(((b.change ?? 0) / maxChange) * 100)}%"
											></span>
										</span>
									{/if}
								</div>
								{#if (b.sharpness ?? null) !== null || (b.seam ?? null) !== null}
									<div class="mt-0.5 flex flex-wrap gap-x-2 text-[11px]">
										{#if b.sharpness !== null && b.sharpness !== undefined}
											<span
												class="text-gray-500"
												title="Fine detail in the region compared with the image (above 1: sharper)"
												>{sharpText(b.sharpness)}</span
											>
										{/if}
										{#if b.seam !== null && b.seam !== undefined}
											<span
												class={b.seam > 1.5 ? 'text-amber-600' : 'text-gray-500'}
												title="Edges along the region's border compared with edges beside it: about 1 = no visible seam, above 1.5 a visible one"
												>seam {b.seam.toFixed(1)}</span
											>
										{/if}
									</div>
								{/if}
								<div class="mt-1 flex flex-wrap gap-x-2 text-xs">
									{#if zoom}
										<button
											type="button"
											class="font-medium text-indigo-600 hover:underline disabled:opacity-50 dark:text-indigo-400"
											disabled={busy}
											title="Into {zoom.session
												.source}: downscaled, colour matched, only the region changes"
											onclick={() => paste(b)}>Paste back</button
										>
									{/if}
									<button
										type="button"
										class="text-indigo-600 hover:underline disabled:opacity-50 dark:text-indigo-400"
										disabled={busy}
										onclick={() => continueFrom(b)}>Continue from here</button
									>
									<button
										type="button"
										class="text-indigo-600 hover:underline dark:text-indigo-400"
										onclick={() => useAsInput(b)}>Use as input</button
									>
									<button
										type="button"
										class="text-indigo-600 hover:underline dark:text-indigo-400"
										title="Save this branch (PNG with its settings)"
										onclick={() =>
											downloadBase64(
												b.image_base64,
												labFileName({
													tool: 'explore',
													map: 'branch',
													item: b.label,
													seed: start?.seed,
													model: lab.base.model_id
												})
											)}>↓ Save</button
									>
								</div>
							</div>
						{/each}
					</div>
				{/if}
			</div>
		{/if}

		{#if !compact}
			<div class="{ui.card} space-y-3">
				<h3 class="font-semibold">4 · Zoom in</h3>
				<p class={ui.help}>
					Small details (eyes, hands, text) get the model's full resolution: the region and a margin
					are cropped, upscaled to {zoomSize} px and explored here. Branch it with
					<b>Fix detail</b>, then <b>Paste back</b> the best branch: only the region changes, its colours
					matched.
				</p>
				<div class="flex flex-wrap items-end gap-3">
					<label class="text-xs"
						>Margin
						<select class={ui.sized(ui.smallInput, 'w-32')} bind:value={zoomContext}>
							<option value={0.25}>small</option>
							<option value={0.5}>medium</option>
							<option value={1}>large</option>
						</select>
					</label>
					<button
						type="button"
						class={ui.secondaryButton}
						disabled={busy || !explore.mask}
						title={explore.mask ? '' : 'Mark the region first'}
						onclick={() => zoomIn(zoomContext)}>Zoom into the region</button
					>
				</div>
				<div class="space-y-2 border-t border-gray-200 pt-3 dark:border-gray-700">
					<p class={ui.help}>
						<b>Find</b> asks a detector (OWLv2 or Grounding DINO, under Models → Vision) where the
						faces, eyes, hands or text are. Click a found region to mark it, or let
						<b>Auto fix</b> do each: zoom in, {redrawWith
							? `let ${redrawWith} draw ${fixCandidates} candidates (Drawn by, under Branch)`
							: `branch ${fixCandidates} candidates that keep the structure`}, paste back the best
						(more detail, the look kept, no seam). With nothing found it fixes the marked region.
					</p>
					<div class="flex flex-wrap items-center gap-1.5 text-xs">
						{#each FIND_TARGETS as t (t)}
							<button
								type="button"
								class="rounded-full border px-2 py-0.5 {findTargets.includes(t)
									? 'border-indigo-500 bg-indigo-50 text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300'
									: 'border-gray-300 text-gray-600 dark:border-gray-600 dark:text-gray-400'}"
								aria-pressed={findTargets.includes(t)}
								onclick={() => toggleTarget(t)}>{t}</button
							>
						{/each}
						<input
							class={ui.sized(ui.smallInput, 'w-44')}
							placeholder="or name it: a cat, a logo"
							bind:value={findCustom}
						/>
						<button
							type="button"
							class={ui.secondaryButton}
							disabled={busy || !findList().length}
							onclick={find}>Find</button
						>
					</div>
					{#if explore.found?.regions.length}
						<div class="flex flex-wrap gap-1.5 text-xs">
							{#each explore.found.regions as r, i (i)}
								<span
									class="inline-flex items-center gap-1 rounded border border-gray-200 px-1.5 py-0.5 dark:border-gray-700"
								>
									<input
										type="checkbox"
										aria-label="Fix {r.label} {i + 1}"
										checked={fixPicked.includes(i)}
										onchange={(e) =>
											(fixPicked = e.currentTarget.checked
												? [...fixPicked, i]
												: fixPicked.filter((x) => x !== i))}
									/>
									<button
										type="button"
										class="hover:underline"
										title="Mark it (box {r.box.join(', ')})"
										onclick={() => (explore.mask = r.mask_base64)}
										>{r.label} {Math.round(r.score * 100)}%</button
									>
								</span>
							{/each}
							<span class="text-gray-500">by {explore.found.detector}</span>
						</div>
					{/if}
					<div class="flex flex-wrap items-end gap-3">
						<label class="text-xs"
							>Candidates
							<select class={ui.sized(ui.smallInput, 'w-20')} bind:value={fixCandidates}>
								<option value={2}>2</option>
								<option value={4}>4</option>
								<option value={6}>6</option>
								<option value={8}>8</option>
							</select>
						</label>
						<button
							type="button"
							class={ui.primaryButton}
							disabled={busy || (!explore.mask && !pickedCount)}
							title={explore.mask || pickedCount ? '' : 'Find regions or mark one first'}
							onclick={fixFound}>Auto fix</button
						>
					</div>
					{#if explore.autofix}
						{@const a = explore.autofix}
						<ul class="space-y-0.5 text-xs text-gray-600 dark:text-gray-400">
							{#each a.regions as r, i (i)}
								{@const c = r.candidates[r.chosen]}
								<li>
									{r.label ?? 'region'} ({r.box[2] - r.box[0]}×{r.box[3] - r.box[1]} px, zoomed ×{r.factor.toFixed(
										1
									)}): candidate {r.chosen + 1} of {r.candidates.length} · {sharpText(c?.detail)} · change
									{c?.identity.toFixed(1)} · seam {c?.seam?.toFixed(1) ?? '–'}
								</li>
							{/each}
							<li>
								Now explored as the picture · {(a.performance_ms / 1000).toFixed(1)} s · branch it again
								or Back to compare
							</li>
						</ul>
					{/if}
				</div>
				<div class="border-t border-gray-200 pt-3 dark:border-gray-700">
					<p class={ui.help}>
						<b>Upscale by tiles</b>: enlarges the whole image, then redraws it tile by tile at the
						model's size, each tile keeping its structure ({lockLow
							? 'as set under Branch'
							: 'forms, about 32 px'}) and the pixels its neighbours already drew.
					</p>
					<div class="mt-2 flex flex-wrap items-end gap-3">
						<label class="text-xs"
							>Factor
							<select class={ui.sized(ui.smallInput, 'w-20')} bind:value={upscaleFactor}>
								<option value={2}>×2</option>
								<option value={3}>×3</option>
								<option value={4}>×4</option>
							</select>
						</label>
						<label class="text-xs"
							>New detail
							<select class={ui.sized(ui.smallInput, 'w-28')} bind:value={upscaleDetail}>
								<option value={0.7}>subtle</option>
								<option value={0.55}>medium</option>
								<option value={0.4}>strong</option>
							</select>
						</label>
						<button
							type="button"
							class={ui.secondaryButton}
							disabled={busy}
							onclick={() =>
								upscaleImage(
									upscaleFactor,
									Math.min(steps - 1, Math.round(steps * upscaleDetail)),
									lockLow || 4
								)}>Upscale ×{upscaleFactor}</button
						>
					</div>
					{#if explore.upscaled}
						{@const u = explore.upscaled}
						<div class="mt-3 space-y-2">
							<LabImage
								b64={u.image_base64}
								alt="Upscaled image"
								wrap="inline-block max-w-full"
								class="max-h-96 max-w-full rounded"
								file={{ tool: 'explore', map: 'upscale', seed: u.seed, model: lab.base.model_id }}
							/>
							<p class={ui.help}>
								{u.width} × {u.height} · {u.tiles} tiles from step {u.step} · saved to the gallery · {(
									u.performance_ms / 1000
								).toFixed(1)} s
							</p>
							<div class="flex flex-wrap gap-2">
								<button
									type="button"
									class={ui.secondaryButton}
									disabled={busy}
									onclick={exploreUpscaled}>Explore it</button
								>
								<button
									type="button"
									class={ui.secondaryButton}
									onclick={() => useAsInitImage(ui.png(u.image_base64), u.parameters)}
									>Use as input</button
								>
							</div>
						</div>
					{/if}
				</div>
			</div>

			<div class="{ui.card} space-y-3">
				<h3 class="font-semibold">5 · Pan, zoom out, turn</h3>
				<p class={ui.help}>
					Move the view: the kept part stays exactly; the new part (pre-filled with a smooth
					continuation of the kept one) and a ring along the seam are marked. <b>Start</b> sets
					where branches begin: <i>anchored</i> lets the pre-fill set the layout, so the model
					continues the picture instead of composing a new one around it; <i>free</i> starts from
					noise. The <b>prompt for the new part</b> asks for the surroundings by default (the
					picture's own prompt would ask for its subject again), or a vision model describes them
					(✨ Describe's model); edit it above. Render branches, compare (each shows its
					<i>seam</i>: about 1 = invisible), and <b>Continue from here</b> on the best one. Pans
					build a panorama. With an inpainting model under Branch → <b>Drawn by</b> (FLUX.1 Fill,
					SD/SDXL inpainting) the new part is drawn by it: <b>Redraw</b>, new <i>all</i>.
					<b>Turn</b> rotates the view a few degrees by depth (a depth model, or the height map of a PBR
					set explored from Maps): near things move against far ones and what was hidden is marked the
					same way.
				</p>
				<div class="flex flex-wrap items-end gap-3">
					<div class="flex items-center gap-1" role="group" aria-label="Pan">
						{#each [['←', -1, 0], ['↑', 0, -1], ['↓', 0, 1], ['→', 1, 0]] as [arrow, x, y] (arrow)}
							<button
								type="button"
								class={ui.secondaryButton}
								disabled={busy}
								title="Pan {arrow} by {panAmount * 100} %"
								onclick={() =>
									move({ move: 'pan', dx: Number(x) * panAmount, dy: Number(y) * panAmount })}
								>{arrow}</button
							>
						{/each}
					</div>
					<label class="text-xs"
						>Prompt for the new part
						<select class={ui.sized(ui.smallInput, 'w-64')} bind:value={movePrompt}>
							<option value="scene">the surroundings (works as it is)</option>
							<option value="describe">a vision model describes the surroundings</option>
							<option value="keep">keep the picture's prompt</option>
						</select>
					</label>
					<label class="text-xs"
						>Start
						<select class={ui.sized(ui.smallInput, 'w-64')} bind:value={moveStart}>
							{#each Object.entries(MOVE_STARTS) as [key, [, , text]] (key)}<option value={key}
									>{text}</option
								>{/each}
						</select>
					</label>
					<label class="text-xs"
						>By
						<select class={ui.sized(ui.smallInput, 'w-20')} bind:value={panAmount}>
							<option value={0.125}>1/8</option>
							<option value={0.25}>1/4</option>
							<option value={0.5}>1/2</option>
						</select>
					</label>
					<div class="flex items-center gap-1" role="group" aria-label="Zoom out">
						<span class="text-xs text-gray-600 dark:text-gray-300">Zoom out</span>
						{#each [1.25, 1.5, 2] as f (f)}
							<button
								type="button"
								class={ui.secondaryButton}
								disabled={busy}
								onclick={() => move({ move: 'out', factor: f })}>×{f}</button
							>
						{/each}
					</div>
				</div>
				<div class="flex flex-wrap items-end gap-3">
					<div class="flex items-center gap-1" role="group" aria-label="Turn">
						<span
							class="text-xs text-gray-600 dark:text-gray-300"
							title="Turn the view slightly around the focal plane by depth: near things move against far ones, what was hidden is marked to draw"
							>Turn</span
						>
						{#each [[-1, 0, '↶', 'left'], [1, 0, '↷', 'right'], [0, 1, '⤒', 'up'], [0, -1, '⤓', 'down']] as const as [y, p, label, name] (name)}
							<button
								type="button"
								class={ui.secondaryButton}
								disabled={busy}
								aria-label="Turn {name}"
								onclick={() => turn(y * turnBy, p * turnBy)}>{label}</button
							>
						{/each}
					</div>
					<label class="text-xs"
						>By
						<select class={ui.sized(ui.smallInput, 'w-20')} bind:value={turnBy}>
							<option value={2}>2°</option>
							<option value={4}>4°</option>
							<option value={8}>8°</option>
						</select>
					</label>
					<span class={ui.help}
						>depth: {explore.depth?.label ??
							(useDepth && depthModels.length
								? (depthModel ?? 'the depth model')
								: 'install a depth model (or explore a PBR set from Maps)')}</span
					>
				</div>
				<div class="flex flex-wrap items-center gap-3 text-xs">
					<span
						class="text-gray-600 dark:text-gray-300"
						title="For seamless textures: the wrap edges meet in the middle, marked; branch or redraw there (Keep the region's structure), Continue from here, then shift back"
						>Tile seams</span
					>
					{#if explore.seamShift}
						{@const sc = explore.seamShift.seams}
						<span class="text-gray-500"
							>left–right {sc.x.toFixed(2)} · top–bottom {sc.y.toFixed(2)} (1 = none)</span
						>
						<button
							type="button"
							class={ui.secondaryButton}
							disabled={busy}
							onclick={() => shiftSeams(true)}>Shift back ½</button
						>
					{:else}
						<button
							type="button"
							class={ui.secondaryButton}
							disabled={busy}
							onclick={async () => {
								if (await shiftSeams()) {
									lockLow = lockLow || 4;
									variations = Math.max(variations, 4);
								}
							}}>Shift ½: seams in the middle</button
						>
					{/if}
				</div>
				{#if explore.panorama?.image}
					<p class="flex flex-wrap items-center gap-2 text-xs text-gray-600 dark:text-gray-300">
						Panorama: {explore.panorama.views + 1} views
						<button
							type="button"
							class="text-indigo-600 hover:underline dark:text-indigo-400"
							onclick={savePanorama}>↓ Save the panorama (with this view)</button
						>
					</p>
				{/if}
			</div>

			<div class="{ui.card} space-y-3">
				<h3 class="font-semibold">6 · Refocus</h3>
				<p class={ui.help}>
					Moves the focus to the marked region: a lens blur by depth (Depth Anything 3 or V2 from
					the Models tab → Vision; without one, the region itself is the near plane). Then the model
					redraws where the picture has nothing: <b>newly in focus</b> (soft before: marked for
					<i>Deblur</i>) and the
					<b>revealed background</b> behind blurred foreground edges. For emphasis without blur, use
					<i>Guidance in the region / outside</i> under Branch.
				</p>
				<div class="flex flex-wrap items-end gap-3">
					<label class="text-xs"
						>Aperture (blur) <b>{aperture}</b>
						<input
							type="range"
							min="2"
							max="32"
							step="1"
							class="block w-36"
							bind:value={aperture}
						/>
					</label>
					<label class="text-xs"
						>Depth of field
						<select class={ui.sized(ui.smallInput, 'w-28')} bind:value={depthOfField}>
							<option value={0.03}>shallow</option>
							<option value={0.08}>medium</option>
							<option value={0.2}>deep</option>
						</select>
					</label>
					{#if explore.depth}
						<label class="flex items-center gap-1 text-xs"
							><input type="checkbox" bind:checked={useGivenDepth} /> Use {explore.depth
								.label}</label
						>
					{/if}
					<label class="flex items-center gap-1 text-xs"
						><input type="checkbox" bind:checked={useDepth} /> Depth model</label
					>
					{#if useDepth && depthModels.length > 1}
						<select
							class={ui.sized(ui.smallInput, 'w-44')}
							aria-label="Depth model"
							bind:value={depthModel}
						>
							<option value={null}>Automatic</option>
							{#each depthModels as m (m)}<option value={m}>{m}</option>{/each}
						</select>
					{:else if useDepth && !depthModels.length}
						<span class={ui.help}>none installed: the region is the near plane</span>
					{/if}
					<button
						type="button"
						class={ui.secondaryButton}
						disabled={busy || (!explore.mask && !useDepth)}
						onclick={refocus}
						>{explore.mask ? 'Refocus on the marked region' : 'Refocus on the middle'}</button
					>
				</div>
				{#if explore.refocused}
					{@const r = explore.refocused}
					<div class="flex flex-wrap items-start gap-3">
						<LabImage
							b64={r.depth_base64}
							alt="Depth: white is near"
							wrap="inline-block w-32"
							class="h-auto w-full rounded"
							file={{ tool: 'explore', map: 'depth', model: r.depth_model ?? 'region' }}
						/>
						<div class="space-y-1 text-xs">
							<p class="text-gray-600 dark:text-gray-300">
								Focus at nearness {r.focus.toFixed(2)} · {r.depth_model ?? 'no depth model'} · detail
								×{r.sharpness.toFixed(2)} · saved to the gallery
							</p>
							{#if r.note}<p class={ui.help}>{r.note}</p>{/if}
							<div class="flex flex-wrap gap-2">
								<button
									type="button"
									class={ui.secondaryButton}
									disabled={!r.in_focus_mask_base64}
									onclick={() => markRefocus('focus')}>Mark: newly in focus</button
								>
								<button
									type="button"
									class={ui.secondaryButton}
									disabled={!r.revealed_mask_base64}
									onclick={() => markRefocus('revealed')}>Mark: revealed background</button
								>
							</div>
						</div>
					</div>
				{/if}
			</div>
		{/if}
	{/if}
</div>
