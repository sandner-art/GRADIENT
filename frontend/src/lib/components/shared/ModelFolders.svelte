<!-- frontend/src/lib/components/shared/ModelFolders.svelte -->
<!-- Model folders on any drive: GRADIENT's own, a ComfyUI or an A1111/Forge `models` folder.
     All are searched; downloads go to the one chosen (a GRADIENT-layout folder). -->
<script lang="ts">
	import { get, put } from '#lib/apiClient.js';
	import { apiErrorMessage } from '#lib/utils/format.js';

	interface Folder {
		path: string;
		layout: 'gradient' | 'comfyui' | 'a1111';
		source: string;
		exists: boolean;
		downloads: boolean;
		free_gb?: number;
	}
	interface View {
		locations: Folder[];
		download_dir: string;
	}
	interface Props {
		/** called after a change, so the model lists reload */
		onchange?: () => void;
	}
	let { onchange }: Props = $props();

	const LAYOUT: Record<string, string> = {
		gradient: 'GRADIENT',
		comfyui: 'ComfyUI',
		a1111: 'A1111 / Forge'
	};
	let view = $state<View | null>(null);
	let path = $state('');
	let layout = $state<'auto' | 'gradient' | 'comfyui' | 'a1111'>('auto');
	let error = $state<string | null>(null);
	let busy = $state(false);

	async function load() {
		try {
			view = await get<View>('/models/locations');
		} catch (e) {
			error = apiErrorMessage(e);
		}
	}
	$effect(() => {
		void load();
	});

	const added = $derived(view?.locations.filter((l) => l.source === 'models tab') ?? []);

	async function save(locations: { path: string; layout: string }[], downloadDir: string | null) {
		busy = true;
		try {
			view = await put<View>('/models/locations', { locations, download_dir: downloadDir });
			error = null;
			onchange?.();
			return true;
		} catch (e) {
			error = apiErrorMessage(e);
			return false;
		} finally {
			busy = false;
		}
	}
	const current = () => added.map((l) => ({ path: l.path, layout: l.layout }));
	const chosenDownload = () =>
		view && view.locations.some((l) => l.downloads && l.source === 'models tab')
			? view.download_dir
			: null;

	async function add() {
		const p = path.trim();
		if (!p) return;
		if (await save([...current(), { path: p, layout }], chosenDownload())) path = '';
	}
	function remove(f: Folder) {
		const rest = current().filter((l) => l.path !== f.path);
		return save(rest, f.downloads ? null : chosenDownload());
	}
	function downloadsTo(f: Folder) {
		return save(current(), f.path);
	}
</script>

<div class="space-y-2 text-sm">
	{#if error}<p class="text-red-600 dark:text-red-400" role="alert">{error}</p>{/if}
	{#if view}
		<ul class="space-y-1">
			{#each view.locations as f (f.path)}
				<li class="flex flex-wrap items-center gap-2">
					<code class="text-xs break-all {f.exists ? '' : 'text-red-600 line-through'}"
						>{f.path}</code
					>
					<span
						class="rounded bg-gray-100 px-1.5 text-xs text-gray-600 dark:bg-gray-700 dark:text-gray-300"
						>{LAYOUT[f.layout]}</span
					>
					{#if f.free_gb !== undefined}<span class="text-xs text-gray-500">{f.free_gb} GB free</span
						>{/if}
					{#if f.downloads}
						<span class="text-xs font-medium text-emerald-700 dark:text-emerald-400"
							>downloads go here</span
						>
					{:else if f.layout === 'gradient' && f.exists}
						<button
							type="button"
							class="text-xs text-indigo-600 hover:underline disabled:opacity-50 dark:text-indigo-400"
							disabled={busy}
							onclick={() => downloadsTo(f)}>download here</button
						>
					{/if}
					{#if f.source === 'models tab'}
						<button
							type="button"
							class="text-xs text-gray-500 hover:text-red-600 disabled:opacity-50"
							disabled={busy}
							aria-label="Remove {f.path}"
							onclick={() => remove(f)}>remove</button
						>
					{:else}
						<span
							class="text-xs text-gray-400"
							title="Set in config/config.yaml or GRADIENT_MODEL_DIR">({f.source})</span
						>
					{/if}
				</li>
			{/each}
		</ul>
		<div class="flex flex-wrap items-center gap-2">
			<input
				class="min-w-64 flex-1 rounded border border-gray-300 px-2 py-1 text-xs dark:border-gray-600 dark:bg-gray-700"
				placeholder="Add a folder: D:\ai_models, or ComfyUI\models, or stable-diffusion-webui\models"
				aria-label="Model folder to add"
				bind:value={path}
				onkeydown={(e) => e.key === 'Enter' && add()}
			/>
			<select
				class="rounded border border-gray-300 px-1 py-1 text-xs dark:border-gray-600 dark:bg-gray-700"
				aria-label="Layout of the folder"
				bind:value={layout}
			>
				<option value="auto">layout: detect</option>
				<option value="gradient">GRADIENT</option>
				<option value="comfyui">ComfyUI models</option>
				<option value="a1111">A1111 / Forge models</option>
			</select>
			<button
				type="button"
				class="rounded bg-indigo-600 px-2 py-1 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
				disabled={busy || !path.trim()}
				onclick={add}>Add folder</button
			>
		</div>
		<p class="text-xs text-gray-500">
			All folders are searched (the first wins when two have a model of the same name). A ComfyUI or
			A1111 folder is read in its own layout, sub-folders included; its files stay that app's
			(GRADIENT doesn't delete them). Downloads go to a GRADIENT-layout folder.
		</p>
	{/if}
</div>
