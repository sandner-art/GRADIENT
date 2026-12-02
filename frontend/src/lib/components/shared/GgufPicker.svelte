<!-- frontend/src/lib/components/shared/GgufPicker.svelte -->
<!-- GGUF files of a model's denoiser, from the repos the catalog names: pick one, it downloads
     into the diffusion checkpoints folder and then shows under Precision. -->
<script lang="ts">
	import { get, post } from '#lib/apiClient.js';
	import { apiErrorMessage } from '#lib/utils/format.js';

	interface Props {
		repos: string[];
		/** after a download started (the caller re-reads the precision options later) */
		onstarted?: () => void;
	}
	let { repos, onstarted }: Props = $props();

	let open = $state(false);
	let files = $state<{ repo: string; path: string; size_gb: number }[]>([]);
	let error = $state<string | null>(null);
	let note = $state<string | null>(null);
	let loading = $state(false);

	async function list() {
		open = !open;
		if (!open || files.length) return;
		loading = true;
		error = null;
		try {
			const lists = await Promise.all(
				repos.map(async (repo) =>
					(
						await get<{ path: string; size_gb: number }[]>(
							`/models/hf-files?repo_id=${encodeURIComponent(repo)}&suffix=.gguf`
						)
					).map((f) => ({ repo, ...f }))
				)
			);
			files = lists.flat().sort((a, b) => a.size_gb - b.size_gb);
		} catch (e) {
			error = apiErrorMessage(e);
		} finally {
			loading = false;
		}
	}
	async function download(f: { repo: string; path: string }) {
		try {
			await post('/models/downloads', {
				repo_id: f.repo,
				files: [f.path],
				model_type: 'checkpoints'
			});
			note = `Downloading ${f.path.split('/').pop()} (Models tab shows the progress); it appears under Precision when done.`;
			onstarted?.();
		} catch (e) {
			error = apiErrorMessage(e);
		}
	}
</script>

<div class="mt-1 text-xs">
	<button
		type="button"
		class="text-indigo-600 hover:underline dark:text-indigo-400"
		aria-expanded={open}
		onclick={list}>{open ? 'Hide GGUF files' : 'Get a GGUF…'}</button
	>
	{#if open}
		{#if loading}<p class="text-gray-500">Listing {repos.join(', ')}…</p>{/if}
		{#if error}<p class="text-red-600 dark:text-red-400" role="alert">{error}</p>{/if}
		{#if files.length}
			<ul class="mt-1 max-h-48 space-y-0.5 overflow-y-auto">
				{#each files as f (f.repo + f.path)}
					<li class="grid grid-cols-[minmax(0,1fr)_4.5rem_auto] items-center gap-2">
						<span class="truncate" title="{f.repo}/{f.path}">{f.path.split('/').pop()}</span>
						<span class="text-right text-gray-500">{f.size_gb} GB</span>
						<button
							type="button"
							class="shrink-0 rounded border border-gray-300 px-1.5 hover:bg-gray-50 dark:border-gray-600 dark:hover:bg-gray-700"
							onclick={() => download(f)}>Download</button
						>
					</li>
				{/each}
			</ul>
			<p class="mt-1 text-gray-500">
				Q8_0 is closest to full precision; Q4 files are about a third of its size. From {repos.join(
					', '
				)}.
			</p>
		{/if}
	{/if}
	{#if note}<p class="text-emerald-700 dark:text-emerald-400" role="status">{note}</p>{/if}
</div>
