<!-- frontend/src/lib/components/gallery/ScriptRuns.svelte -->
<!-- An experiment's script runs: status, output, stop. Follows them while they run. -->
<script lang="ts">
	import { onDestroy, untrack } from 'svelte';
	import * as ui from '#lib/lab/ui.js';
	import { duration, listRuns, statsLine, stopRun, type ScriptRunView } from '#lib/scripts.js';
	import { notify } from '#lib/stores/ui.svelte.js';
	import { apiErrorMessage } from '#lib/utils/format.js';

	interface Props {
		experiment: string;
		/** bump to reload (e.g. after starting a run) */
		version?: number;
		/** a run ended: files and runs may have changed */
		onfinished?: () => void;
	}
	let { experiment, version = 0, onfinished }: Props = $props();

	let runs = $state<ScriptRunView[]>([]);
	let timer: ReturnType<typeof setTimeout> | null = null;

	async function load() {
		if (timer) clearTimeout(timer);
		try {
			const before = runs.filter((r) => r.status === 'running').length;
			runs = (await listRuns(experiment)).runs;
			const running = runs.filter((r) => r.status === 'running').length;
			if (running < before) onfinished?.();
			if (running) timer = setTimeout(load, 2000);
		} catch {
			timer = setTimeout(load, 5000);
		}
	}

	$effect(() => {
		void version;
		void experiment;
		untrack(() => load()); // load reads runs: don't make that a dependency
	});
	onDestroy(() => {
		if (timer) clearTimeout(timer);
	});

	async function stop(id: string) {
		try {
			await stopRun(id);
			await load();
		} catch (e) {
			notify(apiErrorMessage(e), 'error');
		}
	}

	const tone: Record<string, string> = {
		running: 'text-indigo-700 dark:text-indigo-300',
		done: 'text-emerald-700 dark:text-emerald-300',
		failed: 'text-red-700 dark:text-red-300',
		stopped: 'text-gray-600 dark:text-gray-300'
	};
</script>

{#if runs.length}
	<div>
		<h4 class="mb-1 text-sm font-medium">Script runs</h4>
		<ul class="space-y-2">
			{#each runs as r (r.id)}
				<li class="rounded border border-gray-200 p-2 text-xs dark:border-gray-700">
					<div class="flex flex-wrap items-center gap-2">
						<span class="font-medium">{r.title}</span>
						<span class={tone[r.status]}
							>{r.status}{r.status === 'failed' ? ` (exit ${r.returncode})` : ''}</span
						>
						<span class="text-gray-500">{duration(r.seconds)} · {r.log_file}</span>
						{#if r.status === 'running'}
							<button
								type="button"
								class="ml-auto text-red-600 hover:underline"
								onclick={() => stop(r.id)}>Stop</button
							>
						{/if}
					</div>
					{#if r.machine}
						<p class="mt-1 text-gray-500" title="Recorded in {r.info_file ?? 'the run info'}">
							{r.machine}
						</p>
					{/if}
					{#if r.stats && statsLine(r.stats)}
						<p class="text-gray-500">{statsLine(r.stats)}</p>
					{/if}
					{#if r.tail.length}
						<pre
							class="mt-1 max-h-40 overflow-auto rounded bg-gray-50 p-2 font-mono text-[11px] whitespace-pre-wrap dark:bg-gray-900">{r.tail
								.slice(-12)
								.join('\n')}</pre>
					{/if}
				</li>
			{/each}
		</ul>
		<p class={ui.help}>
			Output of runs since the app started; the full log is in the experiment's scripts/ folder.
			Each run's machine, models (with their hashes) and peak memory are kept in its
			<code>run-….json</code> under Files and in the log, and go with an export.
		</p>
	</div>
{/if}
