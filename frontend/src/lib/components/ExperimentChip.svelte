<!-- frontend/src/lib/components/ExperimentChip.svelte -->
<!-- The active experiment in the header: new jobs join it. Switch, stop, or start one here. -->
<script lang="ts">
	import { onMount } from 'svelte';
	import { activateExperiment, createExperiment, deactivateExperiments } from '#lib/experiments.js';
	import * as ui from '#lib/lab/ui.js';
	import {
		activeExperiment,
		experiments,
		refreshExperiments
	} from '#lib/stores/experiment.svelte.js';
	import { goTo, notify, openGallery, ui as appUi } from '#lib/stores/ui.svelte.js';
	import { apiErrorMessage } from '#lib/utils/format.js';

	let open = $state(false);
	let busy = $state(false);
	let name = $state('');

	onMount(() => {
		refreshExperiments().catch(() => {
			/* the connection banner reports a missing backend */
		});
	});

	const active = $derived(activeExperiment());
	const others = $derived(
		experiments.items.filter((e) => e.status === 'open' && e.uuid !== experiments.active)
	);

	async function toggle() {
		open = !open;
		if (open) await refreshExperiments().catch(() => {});
	}

	async function run(fn: () => Promise<unknown>, done: string) {
		busy = true;
		try {
			await fn();
			await refreshExperiments();
			notify(done, 'success', undefined, 2500);
		} catch (e) {
			notify(apiErrorMessage(e), 'error');
		} finally {
			busy = false;
		}
	}

	function manage() {
		open = false;
		appUi.galleryView = 'experiments';
		goTo('gallery');
	}
</script>

<svelte:window
	onkeydown={(e) => {
		if (e.key === 'Escape' && open) open = false;
	}}
/>

<div class="relative">
	<button
		type="button"
		class="flex max-w-56 items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-sm {active
			? 'border-emerald-500 text-emerald-800 dark:text-emerald-200'
			: 'border-gray-300 text-gray-500 dark:border-gray-600 dark:text-gray-400'}"
		aria-expanded={open}
		title={active
			? `Experiment "${active.name}" is active: new jobs join it`
			: 'No active experiment'}
		onclick={toggle}
	>
		<span
			class="h-2 w-2 flex-none rounded-full"
			class:bg-emerald-500={!!active}
			class:bg-gray-300={!active}
			aria-hidden="true"
		></span>
		<span class="truncate">{active ? active.name : 'Experiment'}</span>
	</button>

	{#if open}
		<div
			class="absolute right-0 z-40 mt-2 w-80 space-y-3 rounded-lg border border-gray-200 bg-white p-3 text-sm shadow-lg dark:border-gray-700 dark:bg-gray-800"
			role="dialog"
			aria-label="Active experiment"
		>
			{#if active}
				<div>
					<p class="font-medium">{active.name}</p>
					{#if active.question}<p class="text-xs text-gray-600 dark:text-gray-300">
							{active.question}
						</p>{/if}
					<p class="mt-1 text-xs text-gray-500">
						{active.runs} run{active.runs === 1 ? '' : 's'} · {active.images} image{active.images ===
						1
							? ''
							: 's'} · jobs you queue now join it
					</p>
					<div class="mt-2 flex flex-wrap gap-2">
						<button
							type="button"
							class={ui.secondaryButton}
							disabled={!active.images}
							onclick={() => {
								open = false;
								openGallery({ experiment: active.uuid });
							}}>Show images</button
						>
						<button
							type="button"
							class={ui.secondaryButton}
							disabled={busy}
							onclick={() => run(deactivateExperiments, 'No active experiment')}>Stop</button
						>
					</div>
				</div>
			{:else}
				<p class="text-xs text-gray-500">
					No active experiment: jobs are not grouped. Start one to collect the runs, timings and
					notes of a question.
				</p>
			{/if}

			{#if others.length}
				<div>
					<label class={ui.label} for="exp_switch">{active ? 'Switch to' : 'Continue'}</label>
					<select
						id="exp_switch"
						class={ui.smallInput}
						disabled={busy}
						value=""
						onchange={(e) => {
							const uuid = e.currentTarget.value;
							const exp = others.find((x) => x.uuid === uuid);
							if (exp) run(() => activateExperiment(uuid), `${exp.name} is active`);
						}}
					>
						<option value="" disabled>Choose…</option>
						{#each others as e (e.uuid)}<option value={e.uuid}>{e.name}</option>{/each}
					</select>
				</div>
			{/if}

			<div>
				<label class={ui.label} for="exp_quick">New experiment</label>
				<div class="flex gap-2">
					<input
						id="exp_quick"
						class={ui.smallInput}
						bind:value={name}
						maxlength="200"
						placeholder="Name"
						onkeydown={(e) => {
							if (e.key === 'Enter' && name.trim())
								run(async () => {
									await createExperiment(name.trim());
									name = '';
								}, 'Started: new jobs join it');
						}}
					/>
					<button
						type="button"
						class={ui.secondaryButton}
						disabled={!name.trim() || busy}
						onclick={() =>
							run(async () => {
								await createExperiment(name.trim());
								name = '';
							}, 'Started: new jobs join it')}>Start</button
					>
				</div>
			</div>
			<button
				type="button"
				class="text-xs text-indigo-600 hover:underline dark:text-indigo-400"
				onclick={manage}>All experiments, notes, export…</button
			>
		</div>
	{/if}
</div>
