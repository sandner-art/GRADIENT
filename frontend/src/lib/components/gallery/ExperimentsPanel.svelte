<!-- frontend/src/lib/components/gallery/ExperimentsPanel.svelte -->
<!-- Experiments: a question and the runs made to answer it. The active one collects every job
     queued while it is active; notes, a log with job timings, export/import as a zip, queue again. -->
<script lang="ts">
	import { onMount } from 'svelte';
	import {
		activateExperiment,
		createExperiment,
		deactivateExperiments,
		describeEntry,
		exportUrl,
		fmtSeconds,
		forgetExperiment,
		getExperiment,
		importExperiment,
		removeRun,
		requeueExperiment,
		runSummary,
		timesBySetup,
		updateExperiment,
		type ExperimentDetail,
		type ExperimentInfo
	} from '#lib/experiments.js';
	import * as ui from '#lib/lab/ui.js';
	import { experiments, refreshExperiments } from '#lib/stores/experiment.svelte.js';
	import { notify } from '#lib/stores/ui.svelte.js';
	import { apiErrorMessage } from '#lib/utils/format.js';
	import { fileUrl } from '#lib/scripts.js';
	import ScriptRunner from './ScriptRunner.svelte';
	import ScriptRuns from './ScriptRuns.svelte';
	import ProfileCompare from './ProfileCompare.svelte';

	interface Props {
		/** show an experiment's images (or one run's) in the gallery */
		onshow: (uuid: string, run?: string) => void;
		/** runs or images changed */
		onchange?: () => void;
	}
	let { onshow, onchange }: Props = $props();

	let error = $state<string | null>(null);
	let busy = $state<string | null>(null);
	let name = $state('');
	let question = $state('');
	let open = $state<string | null>(null);
	let detail = $state<ExperimentDetail | null>(null);
	let notes = $state('');
	let confirmForget = $state<string | null>(null);
	let showDone = $state(false);
	let compareOpen = $state(false);
	let fileInput = $state<HTMLInputElement | null>(null);
	let scriptVersion = $state(0);
	let viewing = $state<{ name: string; text: string } | null>(null);

	async function view(uuid: string, name: string) {
		if (viewing?.name === name) {
			viewing = null;
			return;
		}
		try {
			const r = await fetch(fileUrl(uuid, name));
			viewing = { name, text: (await r.text()).slice(0, 100_000) };
		} catch (e) {
			notify(apiErrorMessage(e), 'error');
		}
	}
	const isText = (name: string) => /\.(md|txt|csv|json|log)$/i.test(name);
	const isImage = (name: string) => /\.(png|jpe?g|webp)$/i.test(name);
	const size = (n: number) =>
		n < 1024
			? `${n} B`
			: n < 1048576
				? `${(n / 1024).toFixed(0)} KB`
				: `${(n / 1048576).toFixed(1)} MB`;

	async function scriptStarted(uuid: string) {
		await load();
		open = uuid;
		await loadDetail(uuid);
		scriptVersion++;
	}

	async function load() {
		try {
			await refreshExperiments();
			error = null;
		} catch (e) {
			error = apiErrorMessage(e);
		}
	}
	onMount(load);

	async function act(key: string, fn: () => Promise<unknown>, done?: string) {
		busy = key;
		try {
			await fn();
			if (done) notify(done, 'success', undefined, 2500);
			await load();
			if (open) await loadDetail(open, false);
		} catch (e) {
			notify(apiErrorMessage(e), 'error');
		} finally {
			busy = null;
		}
	}

	async function loadDetail(uuid: string, resetNotes = true) {
		try {
			detail = await getExperiment(uuid);
			if (resetNotes) notes = detail.notes;
		} catch (e) {
			notify(apiErrorMessage(e), 'error');
		}
	}

	async function toggleOpen(uuid: string) {
		if (open === uuid) {
			open = null;
			detail = null;
			return;
		}
		open = uuid;
		detail = null;
		await loadDetail(uuid);
	}

	async function start() {
		await act(
			'new',
			async () => {
				const e = await createExperiment(name.trim(), question.trim(), true);
				name = '';
				question = '';
				open = e.uuid;
			},
			'Started: jobs you queue now belong to it'
		);
		if (open) await loadDetail(open);
	}

	async function requeue(e: ExperimentInfo) {
		busy = `requeue:${e.uuid}`;
		try {
			const r = await requeueExperiment(e.uuid);
			const skipped = r.skipped.length
				? ` (${r.skipped.length} skipped: they need an input image)`
				: '';
			notify(
				`Queued ${r.queued.length} job${r.queued.length === 1 ? '' : 's'} again${skipped}`,
				'success'
			);
			if (open === e.uuid) await loadDetail(e.uuid, false);
		} catch (err) {
			notify(apiErrorMessage(err), 'error');
		} finally {
			busy = null;
		}
	}

	async function importFile(file: File | undefined) {
		if (!file) return;
		busy = 'import';
		try {
			const e = await importExperiment(file);
			notify(
				`Imported ${e.name}: ${e.runs} run${e.runs === 1 ? '' : 's'}, ${e.images} images`,
				'success'
			);
			await load();
			open = e.uuid;
			await loadDetail(e.uuid);
			onchange?.();
		} catch (err) {
			notify(apiErrorMessage(err), 'error');
		} finally {
			busy = null;
			if (fileInput) fileInput.value = '';
		}
	}

	/** Download the zip (written into the experiment's exports/ folder too). */
	function download(uuid: string, images: boolean) {
		const a = document.createElement('a');
		a.href = exportUrl(uuid, images);
		a.download = '';
		a.click();
		setTimeout(() => open === uuid && loadDetail(uuid, false), 2500); // its "exported" log line
	}

	async function copy(text: string) {
		try {
			await navigator.clipboard.writeText(text);
			notify('Copied', 'success', undefined, 1500);
		} catch {
			notify('The browser blocked clipboard access', 'error');
		}
	}

	const shown = $derived(experiments.items.filter((e) => showDone || e.status === 'open'));
	const doneCount = $derived(experiments.items.filter((e) => e.status === 'done').length);
	const times = $derived(detail ? timesBySetup(detail.log) : []);
	const fmt = (iso: string | null) => (iso ? new Date(iso).toLocaleString() : '—');
	const time = (iso: string) =>
		new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
</script>

<div class="space-y-3">
	<div class="{ui.card} space-y-3 text-sm">
		<p class={ui.muted}>
			An experiment is a question and the runs made to answer it. While one is
			<strong>active</strong>, every job you queue belongs to it (renders, XYZ grids, Lab tools,
			Explorer branches), and its log records each job's time, model and quantization and the
			request to queue it again. Add earlier images with <strong>Add to experiment</strong> in the Images
			view.
		</p>
		<div class="grid gap-2 sm:grid-cols-[minmax(0,1fr)_minmax(0,2fr)_auto] sm:items-end">
			<div>
				<label class={ui.label} for="exp_name">New experiment</label>
				<input
					id="exp_name"
					class={ui.smallInput}
					bind:value={name}
					placeholder="FLUX.3 Q5 vs full"
					maxlength="200"
					onkeydown={(e) => e.key === 'Enter' && name.trim() && start()}
				/>
			</div>
			<div>
				<label class={ui.label} for="exp_question">Question (optional)</label>
				<input
					id="exp_question"
					class={ui.smallInput}
					bind:value={question}
					placeholder="Does Q5_K_M keep fine detail at 1024 px?"
					maxlength="4000"
				/>
			</div>
			<button
				type="button"
				class={ui.primaryButton}
				disabled={!name.trim() || busy !== null}
				onclick={start}>{busy === 'new' ? 'Starting…' : 'Start'}</button
			>
		</div>
		<div class="flex flex-wrap items-center gap-3">
			{#if experiments.active}
				<button
					type="button"
					class={ui.secondaryButton}
					disabled={busy !== null}
					onclick={() => act('stop', deactivateExperiments, 'No active experiment')}
					>Stop collecting</button
				>
			{/if}
			<label class="{ui.secondaryButton} cursor-pointer">
				{busy === 'import' ? 'Importing…' : 'Import a zip…'}
				<input
					bind:this={fileInput}
					type="file"
					accept=".zip,application/zip"
					class="hidden"
					disabled={busy !== null}
					onchange={(e) => importFile(e.currentTarget.files?.[0])}
				/>
			</label>
			{#if doneCount}
				<label class="flex items-center gap-2 text-xs text-gray-500">
					<input type="checkbox" bind:checked={showDone} /> Show {doneCount} done
				</label>
			{/if}
			{#if experiments.root}
				<span class="ml-auto truncate text-xs text-gray-500" title={experiments.root}
					>Logs and exports: <code>{experiments.root}</code></span
				>
			{/if}
		</div>
	</div>

	<details class={ui.card}>
		<summary class="cursor-pointer text-sm font-medium">Run a script…</summary>
		<p class="{ui.help} mt-1">
			Scripted experiments: a script renders, measures and writes its report into an experiment (a
			new one, named after the script).
		</p>
		<div class="mt-3">
			<ScriptRunner experiment={null} onstarted={(r) => scriptStarted(r.experiment)} />
		</div>
	</details>

	<details class={ui.card} bind:open={compareOpen}>
		<summary class="cursor-pointer text-sm font-medium">Compare profiles…</summary>
		<p class="{ui.help} mt-1">
			The profile cards of model, LoRA, embedding and style profiles side by side.
		</p>
		{#if compareOpen}<div class="mt-3"><ProfileCompare /></div>{/if}
	</details>

	{#if error}<div class={ui.errorBox} role="alert">{error}</div>{/if}
	{#if experiments.loaded && !shown.length}
		<p class="{ui.card} {ui.muted}">
			No {experiments.items.length ? 'open ' : ''}experiments yet.
		</p>
	{/if}

	{#each shown as e (e.uuid)}
		<div class="{ui.card} space-y-2" class:ring-2={e.active} class:ring-emerald-500={e.active}>
			<div class="flex flex-wrap items-start justify-between gap-2">
				<div class="min-w-0">
					<h3 class="font-medium">
						{e.name}
						{#if e.active}<span
								class="ml-1 rounded bg-emerald-100 px-1.5 py-0.5 align-middle text-xs text-emerald-900 dark:bg-emerald-900 dark:text-emerald-100"
								>active</span
							>{/if}
						{#if e.status === 'done'}<span
								class="ml-1 rounded bg-gray-100 px-1.5 py-0.5 align-middle text-xs text-gray-600 dark:bg-gray-900 dark:text-gray-300"
								>done</span
							>{/if}
						{#if e.source}<span
								class="ml-1 rounded bg-sky-100 px-1.5 py-0.5 align-middle text-xs text-sky-900 dark:bg-sky-900 dark:text-sky-100"
								title="Exported {fmt(e.source.exported ?? null)} by GRADIENT {e.source.gradient ??
									'?'}">imported</span
							>{/if}
					</h3>
					{#if e.question}<p class="mt-0.5 text-sm text-gray-700 dark:text-gray-300">
							{e.question}
						</p>{/if}
					<p class="mt-1 text-xs text-gray-500">
						{e.runs} run{e.runs === 1 ? '' : 's'} · {e.images} image{e.images === 1 ? '' : 's'} · updated
						{fmt(e.updated)}
					</p>
				</div>
				<div class="flex flex-none flex-wrap items-center gap-3 text-sm">
					<button
						type="button"
						class="text-indigo-600 hover:underline dark:text-indigo-400"
						disabled={!e.images}
						onclick={() => onshow(e.uuid)}>Show images</button
					>
					{#if e.active}
						<button
							type="button"
							class={ui.secondaryButton}
							disabled={busy !== null}
							onclick={() => act(`a:${e.uuid}`, deactivateExperiments, 'No active experiment')}
							>Stop</button
						>
					{:else}
						<button
							type="button"
							class={ui.secondaryButton}
							disabled={busy !== null}
							title="Jobs you queue from now on belong to it"
							onclick={() =>
								act(`a:${e.uuid}`, () => activateExperiment(e.uuid), `${e.name} is active`)}
							>Activate</button
						>
					{/if}
					<button
						type="button"
						class="text-gray-600 hover:underline dark:text-gray-300"
						aria-expanded={open === e.uuid}
						onclick={() => toggleOpen(e.uuid)}>{open === e.uuid ? 'Close' : 'Details'}</button
					>
				</div>
			</div>

			{#if open === e.uuid}
				{#if !detail || detail.uuid !== e.uuid}
					<p class={ui.muted}>Loading…</p>
				{:else}
					<div class="space-y-3 border-t border-gray-200 pt-3 dark:border-gray-700">
						<div>
							<label class={ui.label} for="notes_{e.uuid}">Notes and findings</label>
							<textarea
								id="notes_{e.uuid}"
								class="{ui.smallInput} min-h-24 font-mono"
								bind:value={notes}
								placeholder="What you looked at, what you saw, what to try next…"></textarea>
							<div class="mt-1 flex gap-2">
								<button
									type="button"
									class={ui.secondaryButton}
									disabled={notes === detail.notes || busy !== null}
									onclick={() =>
										act(`n:${e.uuid}`, () => updateExperiment(e.uuid, { notes }), 'Notes saved')}
									>Save notes</button
								>
								{#if notes !== detail.notes}<span class="self-center text-xs text-amber-700"
										>unsaved</span
									>{/if}
							</div>
						</div>

						{#if times.length}
							<div>
								<h4 class="mb-1 text-sm font-medium">Job times by model</h4>
								<div class="overflow-x-auto">
									<table class="w-full text-left text-xs">
										<thead class="text-gray-500">
											<tr>
												<th class="py-1 pr-3 font-normal">Model · quantization</th>
												<th class="py-1 pr-3 text-right font-normal">Jobs</th>
												<th class="py-1 pr-3 text-right font-normal">Images</th>
												<th
													class="py-1 pr-3 text-right font-normal"
													title="Includes loading the model">First job</th
												>
												<th class="py-1 pr-3 text-right font-normal">Median of the rest</th>
												<th class="py-1 text-right font-normal">Per image</th>
											</tr>
										</thead>
										<tbody>
											{#each times as t (t.key)}
												<tr class="border-t border-gray-100 dark:border-gray-700">
													<td class="py-1 pr-3 font-mono">{t.key}</td>
													<td class="py-1 pr-3 text-right tabular-nums"
														>{t.jobs}{#if t.failed}<span class="text-red-600">
																({t.failed} failed)</span
															>{/if}</td
													>
													<td class="py-1 pr-3 text-right tabular-nums">{t.images}</td>
													<td class="py-1 pr-3 text-right tabular-nums">{fmtSeconds(t.first_s)}</td>
													<td class="py-1 pr-3 text-right tabular-nums">{fmtSeconds(t.median_s)}</td
													>
													<td class="py-1 text-right tabular-nums">{fmtSeconds(t.per_image_s)}</td>
												</tr>
											{/each}
										</tbody>
									</table>
								</div>
								<p class={ui.help}>
									The first job of a model usually includes loading it; compare the medians.
								</p>
							</div>
						{/if}

						<div>
							<h4 class="mb-1 text-sm font-medium">
								Runs
								{#if detail.run_list.length}<span class="font-normal text-gray-500"
										>· {runSummary(detail.run_list)}</span
									>{/if}
							</h4>
							{#if !detail.run_list.length}
								<p class="text-xs text-gray-500">
									None yet. Queue a render, an XYZ grid or a Lab tool while it is active.
								</p>
							{/if}
							<ul class="space-y-1 text-xs">
								{#each detail.run_list as r (r.run_uuid)}
									<li class="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
										<span class="font-mono text-gray-500">{r.run_uuid.slice(0, 8)}</span>
										<span>{r.run_type.replace(/_/g, ' ')}</span>
										{#if r.model_id}<span class="font-mono"
												>{r.model_id}{r.quantization ? ` · ${r.quantization}` : ''}</span
											>{/if}
										<span class="text-gray-500">{r.images} img · {fmt(r.start)}</span>
										{#if r.status !== 'completed'}<span class="text-amber-700">{r.status}</span
											>{/if}
										<span class="ml-auto flex gap-2">
											{#if r.images}<button
													type="button"
													class="text-indigo-600 hover:underline dark:text-indigo-400"
													onclick={() => onshow(e.uuid, r.run_uuid)}>show</button
												>{/if}
											<button
												type="button"
												class="text-gray-500 hover:text-red-600 hover:underline"
												title="Take this run out of the experiment (it stays in the gallery)"
												onclick={() =>
													act(`r:${r.run_uuid}`, async () => {
														await removeRun(e.uuid, r.run_uuid);
														onchange?.();
													})}>remove</button
											>
										</span>
									</li>
								{/each}
							</ul>
						</div>

						{#if detail.files.length}
							<div>
								<h4 class="mb-1 text-sm font-medium">Files</h4>
								<ul class="space-y-1 text-xs">
									{#each detail.files as f (f.name)}
										<li class="flex flex-wrap items-center gap-x-3">
											<button
												type="button"
												class="font-mono text-indigo-600 hover:underline dark:text-indigo-400"
												title="Download {f.name}"
												onclick={() => {
													const a = document.createElement('a');
													a.href = fileUrl(e.uuid, f.name);
													a.download = f.name;
													a.click();
												}}>{f.name}</button
											>
											<span class="text-gray-500">{size(f.size)}</span>
											{#if isText(f.name)}
												<button
													type="button"
													class="text-gray-600 hover:underline dark:text-gray-300"
													onclick={() => view(e.uuid, f.name)}
													>{viewing?.name === f.name ? 'hide' : 'view'}</button
												>
											{/if}
										</li>
										{#if isImage(f.name)}
											<li>
												<img
													src={fileUrl(e.uuid, f.name)}
													alt={f.name}
													class="max-h-72 max-w-full rounded border border-gray-200 dark:border-gray-700"
												/>
											</li>
										{/if}
										{#if viewing?.name === f.name}
											<li>
												<pre
													class="max-h-96 overflow-auto rounded bg-gray-50 p-2 font-mono text-[11px] whitespace-pre-wrap dark:bg-gray-900">{viewing.text}</pre>
											</li>
										{/if}
									{/each}
								</ul>
							</div>
						{/if}

						<ScriptRuns
							experiment={e.uuid}
							version={scriptVersion}
							onfinished={() => {
								load(); // run and image counts on the cards
								loadDetail(e.uuid, false);
								onchange?.();
							}}
						/>
						<details>
							<summary class="cursor-pointer text-sm font-medium">Run a script here</summary>
							<div class="mt-2">
								<ScriptRunner experiment={e.uuid} onstarted={() => scriptVersion++} />
							</div>
						</details>

						<details>
							<summary class="cursor-pointer text-sm font-medium"
								>Log ({detail.log.length} entr{detail.log.length === 1 ? 'y' : 'ies'})</summary
							>
							<ol class="mt-2 max-h-72 space-y-0.5 overflow-y-auto text-xs">
								{#each [...detail.log].reverse() as entry, i (i)}
									<li class="flex gap-2" class:text-red-600={entry.status === 'failed'}>
										<span class="flex-none font-mono text-gray-500" title={entry.time}
											>{time(entry.time)}</span
										>
										{#if entry.imported}<span
												class="flex-none text-sky-700"
												title="From the imported file">↧</span
											>{/if}
										<span class="min-w-0 break-words">{describeEntry(entry)}</span>
									</li>
								{/each}
							</ol>
						</details>

						<div
							class="flex flex-wrap items-center gap-3 border-t border-gray-200 pt-3 text-sm dark:border-gray-700"
						>
							<button
								type="button"
								class={ui.secondaryButton}
								onclick={() => download(e.uuid, true)}>Export with images</button
							>
							<button
								type="button"
								class="text-indigo-600 hover:underline dark:text-indigo-400"
								title="experiment.json, log.jsonl and results.csv only"
								onclick={() => download(e.uuid, false)}>without images</button
							>
							<button
								type="button"
								class={ui.secondaryButton}
								disabled={busy !== null}
								title="Queue every job in its log again (the same requests), into this experiment"
								onclick={() => requeue(e)}
								>{busy === `requeue:${e.uuid}` ? 'Queueing…' : 'Queue again'}</button
							>
							<button
								type="button"
								class={ui.secondaryButton}
								disabled={busy !== null}
								onclick={() =>
									act(
										`s:${e.uuid}`,
										() =>
											updateExperiment(e.uuid, { status: e.status === 'done' ? 'open' : 'done' }),
										e.status === 'done' ? 'Reopened' : 'Marked done'
									)}>{e.status === 'done' ? 'Reopen' : 'Mark done'}</button
							>
							<button
								type="button"
								class="text-xs text-gray-500 hover:underline"
								onclick={() => copy(e.folder)}
								title={e.folder}>copy folder path</button
							>
							<button
								type="button"
								class="ml-auto text-red-600 hover:underline"
								title="Delete the experiment; its runs and images stay in the gallery, its folder on disk"
								onclick={() =>
									confirmForget === e.uuid
										? act(`f:${e.uuid}`, async () => {
												await forgetExperiment(e.uuid);
												open = null;
												confirmForget = null;
												onchange?.();
											})
										: (confirmForget = e.uuid)}
								>{confirmForget === e.uuid ? 'Delete? Click again' : 'Delete'}</button
							>
						</div>
					</div>
				{/if}
			{/if}
		</div>
	{/each}
</div>
