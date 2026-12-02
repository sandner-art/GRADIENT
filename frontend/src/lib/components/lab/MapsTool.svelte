<!-- frontend/src/lib/components/lab/MapsTool.svelte -->
<!-- Analysis maps for the Lab's base settings: formation (settle time), sensitivity sweeps
     (CFG, steps, LoRA weight, word weight), seed variance / uncertainty, guidance. -->
<script lang="ts">
	import { persistPart } from '#lib/stores/persist.svelte.js';
	import { post } from '#lib/apiClient.js';
	import { baseProblem, baseRequest, lab, runLabJob } from '#lib/lab/labState.svelte.js';
	import * as ui from '#lib/lab/ui.js';
	import type {
		ExploreStartResponse,
		GuidanceMapResponse,
		SensitivityResponse,
		SweepParameter,
		VarianceResponse
	} from '#lib/types.js';
	import { apiErrorMessage } from '#lib/utils/format.js';
	import LabImage from './LabImage.svelte';
	import LineChart from './LineChart.svelte';

	type Mode = 'formation' | 'sensitivity' | 'variance' | 'guidance';
	const MODES: { id: Mode; label: string; hint: string }[] = [
		{ id: 'formation', label: 'Formation', hint: 'When each place stops changing (1 render)' },
		{ id: 'sensitivity', label: 'Sensitivity sweep', hint: 'CFG, steps, LoRA or word weight' },
		{ id: 'variance', label: 'Seed variance', hint: 'What the prompt fixes, what is chance' },
		{ id: 'guidance', label: 'Guidance', hint: 'Where and when the prompt pushes (1 render)' }
	];
	const PARAMS: { id: SweepParameter; label: string; defaults: string }[] = [
		{ id: 'guidance_scale', label: 'CFG', defaults: '1, 2, 3.5, 5, 7, 9, 12' },
		{ id: 'num_inference_steps', label: 'Steps', defaults: '4, 8, 12, 16, 24, 32, 48' },
		{ id: 'lora_weight', label: 'LoRA weight', defaults: '0, 0.25, 0.5, 0.75, 1, 1.25, 1.5' },
		{ id: 'word_weight', label: 'Word weight', defaults: '0.5, 0.75, 1, 1.25, 1.5, 1.75' }
	];

	let mode = $state<Mode>('formation');
	let error = $state<string | null>(null);
	let model = $state(''); // the model of the shown result (file names)

	// formation
	let formation = $state<ExploreStartResponse | null>(null);
	let formationView = $state<'map' | 'overlay'>('overlay');

	// sensitivity
	let parameter = $state<SweepParameter>('guidance_scale');
	let valuesText = $state(PARAMS[0].defaults);
	let word = $state('');
	let sweep = $state<SensitivityResponse | null>(null);
	let pair = $state(0);

	// variance
	let preset = $state<'seed' | 'uncertainty'>('seed');
	let atText = $state('0.25, 0.5, 0.75');
	let branches = $state(8);
	let variance = $state<VarianceResponse | null>(null);
	let point = $state(0);
	let varianceView = $state<'overlay' | 'map' | 'mean' | 'content'>('overlay');

	// guidance
	let guidance = $state<GuidanceMapResponse | null>(null);
	let guidanceView = $state<'overlay' | 'map'>('overlay');

	// which map and its settings stay across restarts (results are in the gallery)
	persistPart(
		'lab.maps',
		() => ({
			mode,
			formationView,
			parameter,
			valuesText,
			word,
			preset,
			atText,
			branches,
			varianceView,
			guidanceView
		}),
		(v) => {
			const s = v as Partial<{
				mode: Mode;
				formationView: 'map' | 'overlay';
				parameter: SweepParameter;
				valuesText: string;
				word: string;
				preset: 'seed' | 'uncertainty';
				atText: string;
				branches: number;
				varianceView: 'overlay' | 'map' | 'mean' | 'content';
				guidanceView: 'overlay' | 'map';
			}> | null;
			if (!s) return;
			if (s.mode) mode = s.mode;
			if (s.formationView) formationView = s.formationView;
			if (s.parameter) parameter = s.parameter;
			if (typeof s.valuesText === 'string') valuesText = s.valuesText;
			if (typeof s.word === 'string') word = s.word;
			if (s.preset) preset = s.preset;
			if (typeof s.atText === 'string') atText = s.atText;
			if (typeof s.branches === 'number') branches = s.branches;
			if (s.varianceView) varianceView = s.varianceView;
			if (s.guidanceView) guidanceView = s.guidanceView;
		}
	);

	const values = $derived(
		valuesText
			.split(/[,\s]+/)
			.map(Number)
			.filter((v) => Number.isFinite(v))
	);
	const atValues = $derived(
		preset === 'seed'
			? [0]
			: atText
					.split(/[,\s]+/)
					.map(Number)
					.filter((v) => Number.isFinite(v) && v > 0 && v < 1)
	);
	const promptWords = $derived(
		[...new Set(lab.base.prompt.match(/[\p{L}][\p{L}\p{N}'-]{2,}/gu) ?? [])].slice(0, 24)
	);
	const fileBase = (map: string, extra: Record<string, unknown> = {}) => ({
		tool: 'maps',
		map,
		model,
		...extra
	});

	function pickParameter(id: SweepParameter) {
		parameter = id;
		valuesText = PARAMS.find((p) => p.id === id)!.defaults;
	}

	async function run(label: string, fn: () => Promise<void>) {
		error = baseProblem();
		if (error) return;
		if (mode === 'sensitivity' && parameter === 'lora_weight' && !lab.base.lora) {
			error = 'Pick a LoRA in the base settings to sweep its weight.';
			return;
		}
		if (mode === 'sensitivity' && parameter === 'word_weight' && !word.trim()) {
			error = 'Pick the word whose weight to sweep.';
			return;
		}
		await runLabJob(label, async () => {
			try {
				model = lab.base.model_id;
				await fn();
			} catch (e) {
				error = apiErrorMessage(e);
			}
		});
	}

	const runFormation = () =>
		run('Rendering and recording how it formed…', async () => {
			formation = await post<ExploreStartResponse>('/lab/explore/start', {
				base_request: baseRequest(),
				frames: 8
			});
		});

	const runSweep = () =>
		run(
			`Sweeping ${PARAMS.find((p) => p.id === parameter)!.label} (${values.length} renders)…`,
			async () => {
				sweep = await post<SensitivityResponse>('/lab/sensitivity', {
					base_request: baseRequest(),
					parameter,
					values,
					word: parameter === 'word_weight' ? word.trim() : null
				});
				pair = sweep.pairs.reduce((best, p, i, all) => (p.rate > all[best].rate ? i : best), 0);
			}
		);

	const runVariance = () =>
		run(
			preset === 'seed'
				? `Rendering ${branches} new seeds…`
				: `Branching ${branches}× at ${atValues.length} points…`,
			async () => {
				variance = await post<VarianceResponse>('/lab/variance-map', {
					base_request: baseRequest(),
					at: atValues,
					branches
				});
				point = 0;
			}
		);

	const runGuidance = () =>
		run('Rendering and recording the guidance…', async () => {
			guidance = await post<GuidanceMapResponse>('/lab/guidance-map', {
				base_request: baseRequest()
			});
		});

	const pct = (v: number) => `${Math.round(v * 100)}%`;
	const num = (v: number | null | undefined, d = 2) =>
		v === null || v === undefined ? '—' : v.toFixed(d);
	const sweepPoint = $derived(sweep?.pairs[pair] ?? null);
	const varPoint = $derived(variance?.points[point] ?? null);
</script>

<div class="space-y-4">
	<div class={ui.card}>
		<h2 class={ui.heading}>Maps</h2>
		<p class="{ui.muted} mt-1">
			Where and how much the image depends on a setting, on the noise and on the prompt, for the
			base settings. Every map can be saved (hover → ↓ Save) and carries its settings and how to
			read it.
		</p>
		<div class="mt-3 flex flex-wrap gap-2" role="tablist" aria-label="Map">
			{#each MODES as m (m.id)}
				<button
					type="button"
					role="tab"
					aria-selected={mode === m.id}
					class={ui.secondaryButton}
					class:ring-2={mode === m.id}
					title={m.hint}
					onclick={() => (mode = m.id)}>{m.label}</button
				>
			{/each}
		</div>

		<div class="mt-4">
			{#if mode === 'formation'}
				<p class={ui.help}>
					One render, recorded step by step: for every place, the step after which the model's
					predicted final image no longer changes there. Layout settles first, then shapes, then
					texture. The scale is the share of the run, so maps of two models or samplers compare.
				</p>
				<button
					type="button"
					class="{ui.primaryButton} mt-2"
					disabled={!!lab.busy}
					onclick={runFormation}>Map formation</button
				>
			{:else if mode === 'sensitivity'}
				<div class="grid gap-3 sm:grid-cols-[auto_minmax(0,1fr)]">
					<div>
						<span class={ui.label}>Sweep</span>
						<div class="flex flex-wrap gap-1" role="group" aria-label="Parameter">
							{#each PARAMS as p (p.id)}
								<button
									type="button"
									class={ui.secondaryButton}
									class:ring-2={parameter === p.id}
									onclick={() => pickParameter(p.id)}>{p.label}</button
								>
							{/each}
						</div>
					</div>
					<div>
						<label class={ui.label} for="maps_values">Values</label>
						<input id="maps_values" class={ui.input} bind:value={valuesText} />
					</div>
				</div>
				{#if parameter === 'word_weight'}
					<div class="mt-2">
						<label class={ui.label} for="maps_word">Word</label>
						<input
							id="maps_word"
							class={ui.input}
							bind:value={word}
							list="maps_words"
							placeholder="a word of the prompt"
						/>
						<datalist id="maps_words">
							{#each promptWords as w (w)}<option value={w}></option>{/each}
						</datalist>
					</div>
				{:else if parameter === 'lora_weight'}
					<p class="{ui.help} mt-2">
						{lab.base.lora
							? `Sweeps ${lab.base.lora}: where it acts, where it kicks in and where it breaks.`
							: 'Pick a LoRA in the base settings first.'}
					</p>
				{/if}
				<p class="{ui.help} mt-2">
					One render per value, same seed. Between neighbours: how much changed per unit and where.
					Calm stretches are settings that don't matter much here; jumps are where the composition
					flips.
				</p>
				<button
					type="button"
					class="{ui.primaryButton} mt-2"
					disabled={!!lab.busy || values.length < 2}
					onclick={runSweep}>Run sweep ({values.length} renders)</button
				>
			{:else if mode === 'variance'}
				<div class="flex flex-wrap items-end gap-3">
					<div role="group" aria-label="What to measure" class="flex gap-1">
						<button
							type="button"
							class={ui.secondaryButton}
							class:ring-2={preset === 'seed'}
							onclick={() => (preset = 'seed')}>New seeds</button
						>
						<button
							type="button"
							class={ui.secondaryButton}
							class:ring-2={preset === 'uncertainty'}
							onclick={() => (preset = 'uncertainty')}>Uncertainty from a step</button
						>
					</div>
					{#if preset === 'uncertainty'}
						<div>
							<label class={ui.label} for="maps_at">At (share of the run)</label>
							<input id="maps_at" class={ui.input} bind:value={atText} />
						</div>
					{/if}
					<div>
						<label class={ui.label} for="maps_branches">Renders per point</label>
						<input
							id="maps_branches"
							class={ui.input}
							type="number"
							min="2"
							max="16"
							bind:value={branches}
						/>
					</div>
				</div>
				<p class="{ui.help} mt-2">
					{preset === 'seed'
						? 'Renders new seeds and measures the per-pixel spread: bright = left to chance, dark = fixed by the prompt and settings.'
						: 'Keeps the first part of the run and branches with new noise: how much is still undecided at that point (the Explorer’s branches, over the whole image).'}
				</p>
				<button
					type="button"
					class="{ui.primaryButton} mt-2"
					disabled={!!lab.busy || !atValues.length}
					onclick={runVariance}>Map {preset === 'seed' ? 'seed variance' : 'uncertainty'}</button
				>
			{:else}
				<p class={ui.help}>
					One render with CFG above 1, recording at every step the difference between the
					conditional and the unconditional prediction, weighted by its effect on the predicted
					image (σ · w). Guidance-distilled models (FLUX.1 dev, distilled FLUX.2/3, Turbo) have no
					unconditional prediction to compare.
				</p>
				<button
					type="button"
					class="{ui.primaryButton} mt-2"
					disabled={!!lab.busy}
					onclick={runGuidance}>Map guidance</button
				>
			{/if}
		</div>
		{#if error}<div class="{ui.errorBox} mt-3" role="alert">{error}</div>{/if}
	</div>

	{#if mode === 'formation' && formation}
		<div class={ui.card}>
			{#if formation.settle_map_base64}
				<div class="mb-2 flex flex-wrap items-center justify-between gap-2">
					<p class="text-sm">
						Half the image has settled by step <strong>{formation.settle_median}</strong> of
						{formation.steps} · seed {formation.seed}
					</p>
					<div class="flex gap-1" role="group" aria-label="View">
						<button
							type="button"
							class={ui.secondaryButton}
							class:ring-2={formationView === 'overlay'}
							onclick={() => (formationView = 'overlay')}>Over the image</button
						>
						<button
							type="button"
							class={ui.secondaryButton}
							class:ring-2={formationView === 'map'}
							onclick={() => (formationView = 'map')}>Map</button
						>
					</div>
				</div>
				<div class="grid gap-3 md:grid-cols-2">
					<LabImage
						b64={formation.image_base64}
						alt="The render"
						class="h-auto w-full rounded"
						file={fileBase('render', { seed: formation.seed })}
					/>
					<LabImage
						b64={formationView === 'map'
							? formation.settle_map_base64
							: (formation.settle_overlay_base64 ?? formation.settle_map_base64)}
						alt="Settle-time map: dark settled early, bright late"
						class="h-auto w-full rounded"
						file={fileBase(formationView === 'map' ? 'settle-time' : 'settle-time-overlay', {
							seed: formation.seed
						})}
					/>
				</div>
				<p class={ui.help}>Dark: settled early · bright: still changing late in the run.</p>
				{#if formation.settled?.length}
					<LineChart
						points={formation.settled.map((v, k) => ({
							x: k,
							y: v * 100,
							label: `after step ${k}: ${pct(v)} settled`
						}))}
						xLabel="step"
						yLabel="% settled"
						yMax={100}
						description="Share of the image settled after each step"
					/>
				{/if}
			{:else}
				<p class={ui.muted}>
					{formation.note ?? 'No latent preview for this model: the settle map needs one.'}
				</p>
			{/if}
		</div>
	{/if}

	{#if mode === 'sensitivity' && sweep}
		<div class="{ui.card} space-y-3">
			<p class="text-sm">{sweep.summary}</p>
			{#if sweep.notes.length}<p class={ui.help}>{sweep.notes.join(' · ')}</p>{/if}
			<LineChart
				points={sweep.pairs.map((p) => ({
					x: (p.low + p.high) / 2,
					y: p.feature_rate ?? p.rate,
					mark: p.jump,
					label: `${sweep!.label} ${p.low}→${p.high}: ${num(p.rate, 1)} levels per unit${p.feature_rate !== null ? ` · DINO ${num(p.feature_rate, 3)}` : ''}`
				}))}
				xLabel="{sweep.label} (between neighbouring values)"
				yLabel={sweep.feature_model ? 'DINO change per unit' : 'pixel change per unit'}
				selected={pair}
				onpick={(i) => (pair = i)}
				description="Change of the image per unit of {sweep.label}, between neighbouring values"
			/>
			<div class="flex gap-2 overflow-x-auto pb-1">
				{#each sweep.renders as r, i (r.value)}
					<figure class="w-28 flex-none">
						<LabImage
							b64={r.image_base64}
							alt="{sweep.label} {r.value}"
							class="h-auto w-full rounded {i === pair || i === pair + 1
								? 'ring-2 ring-indigo-500'
								: ''}"
							file={fileBase(`${sweep.parameter}-${r.value}`, { seed: sweep.seed })}
						/>
						<figcaption class="text-center text-xs text-gray-600 dark:text-gray-300">
							{sweep.label}
							{r.value}{r.value === sweep.reference_value ? ' (ref.)' : ''}
							<span class="block text-gray-500">Δ {num(r.drift, 1)}</span>
						</figcaption>
					</figure>
				{/each}
			</div>
			{#if sweepPoint}
				<div class="grid gap-3 md:grid-cols-2">
					<figure>
						<LabImage
							b64={sweepPoint.map_base64}
							alt="Where the image changed between {sweepPoint.low} and {sweepPoint.high}"
							class="h-auto w-full rounded"
							file={fileBase(`${sweep.parameter}-change`, {
								item: `${sweepPoint.low}-${sweepPoint.high}`,
								seed: sweep.seed
							})}
						/>
						<figcaption class={ui.help}>
							Where it changed from {sweep.label}
							{sweepPoint.low} to {sweepPoint.high} (one scale for the sweep){sweepPoint.jump
								? ' · a jump'
								: ''}
						</figcaption>
					</figure>
					<table class="h-fit text-left text-xs">
						<thead class="text-gray-500">
							<tr>
								<th class="pr-3 font-normal">{sweep.label}</th>
								<th class="pr-3 text-right font-normal">pixels / unit</th>
								<th class="text-right font-normal">DINO / unit</th>
							</tr>
						</thead>
						<tbody>
							{#each sweep.pairs as p, i (i)}
								<tr
									class="cursor-pointer border-t border-gray-100 dark:border-gray-700"
									class:font-semibold={i === pair}
									onclick={() => (pair = i)}
								>
									<td class="py-0.5 pr-3">{p.low} → {p.high}{p.jump ? ' · jump' : ''}</td>
									<td class="pr-3 text-right tabular-nums">{num(p.rate, 1)}</td>
									<td class="text-right tabular-nums">{num(p.feature_rate, 3)}</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{/if}
		</div>
	{/if}

	{#if mode === 'variance' && variance}
		<div class="{ui.card} space-y-3">
			<p class="text-sm">{variance.summary}</p>
			{#if variance.note}<p class={ui.help}>{variance.note}</p>{/if}
			{#if variance.points.length > 1}
				<LineChart
					points={variance.points.map((p) => ({
						x: p.step,
						y: p.spread,
						label: `from step ${p.step}: ${num(p.spread, 1)} levels`
					}))}
					xLabel="branched at step (of {variance.steps})"
					yLabel="spread (levels)"
					selected={point}
					onpick={(i) => (point = i)}
					description="Per-pixel spread of the branches by the step they start from"
				/>
			{/if}
			{#if varPoint}
				<div class="flex flex-wrap gap-1" role="group" aria-label="View">
					{#each [['overlay', 'Over the image'], ['map', 'Spread map'], ['mean', 'Average image'], ...(varPoint.feature_map_base64 ? [['content', 'Content (DINO)']] : [])] as [id, label] (id)}
						<button
							type="button"
							class={ui.secondaryButton}
							class:ring-2={varianceView === id}
							onclick={() => (varianceView = id as typeof varianceView)}>{label}</button
						>
					{/each}
				</div>
				<div class="grid gap-3 md:grid-cols-2">
					<LabImage
						b64={variance.image_base64}
						alt="The render"
						class="h-auto w-full rounded"
						file={fileBase('render', { seed: variance.seed })}
					/>
					<LabImage
						b64={varianceView === 'map'
							? varPoint.map_base64
							: varianceView === 'mean'
								? varPoint.mean_image_base64
								: varianceView === 'content' && varPoint.feature_map_base64
									? varPoint.feature_map_base64
									: varPoint.overlay_base64}
						alt="Spread of the branches from step {varPoint.step}"
						class="h-auto w-full rounded"
						file={fileBase(varianceView === 'mean' ? 'average' : `spread-${varianceView}`, {
							item: `step${varPoint.step}`,
							seed: variance.seed
						})}
					/>
				</div>
				<div class="flex gap-1 overflow-x-auto">
					{#each varPoint.images_base64 as b64, i (i)}
						<img src={ui.img(b64)} alt="Branch {i + 1}" class="h-20 w-20 flex-none rounded" />
					{/each}
				</div>
			{/if}
		</div>
	{/if}

	{#if mode === 'guidance' && guidance}
		<div class="{ui.card} space-y-3">
			<div class="flex flex-wrap items-center justify-between gap-2">
				<p class="text-sm">{guidance.summary}</p>
				<div class="flex gap-1" role="group" aria-label="View">
					<button
						type="button"
						class={ui.secondaryButton}
						class:ring-2={guidanceView === 'overlay'}
						onclick={() => (guidanceView = 'overlay')}>Over the image</button
					>
					<button
						type="button"
						class={ui.secondaryButton}
						class:ring-2={guidanceView === 'map'}
						onclick={() => (guidanceView = 'map')}>Map</button
					>
				</div>
			</div>
			<div class="grid gap-3 md:grid-cols-2">
				<LabImage
					b64={guidance.image_base64}
					alt="The render"
					class="h-auto w-full rounded"
					file={fileBase('render', { seed: guidance.seed })}
				/>
				<LabImage
					b64={guidanceView === 'map' ? guidance.map_base64 : guidance.overlay_base64}
					alt="Where the prompt pushes the image"
					class="h-auto w-full rounded"
					file={fileBase(guidanceView === 'map' ? 'guidance' : 'guidance-overlay', {
						seed: guidance.seed
					})}
				/>
			</div>
			<LineChart
				points={guidance.push.map((v, k) => ({
					x: k,
					y: v * 100,
					label: `step ${k}: ${pct(v)} of the push`
				}))}
				xLabel="step"
				yLabel="% of the push"
				description="Share of the guidance's push on the predicted image at each step"
			/>
			<div class="grid grid-cols-3 gap-2">
				{#each guidance.phases as ph (ph.name)}
					<figure>
						<LabImage
							b64={ph.map_base64}
							alt="Guidance in the {ph.name} steps"
							class="h-auto w-full rounded"
							file={fileBase(`guidance-${ph.name}`, { seed: guidance.seed })}
						/>
						<figcaption class={ui.help}>
							{ph.name} (steps {ph.steps[0]}–{ph.steps[ph.steps.length - 1]})
						</figcaption>
					</figure>
				{/each}
			</div>
			<p class={ui.help}>
				{guidance.method === 'batched' ? 'Batched CFG' : 'True CFG (two calls)'} · one colour scale for
				the three phases.
			</p>
		</div>
	{/if}
</div>
