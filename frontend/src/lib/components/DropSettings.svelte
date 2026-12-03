<!-- frontend/src/lib/components/DropSettings.svelte -->
<!-- Drop an image anywhere: read the settings inside it (GRADIENT, A1111/Forge, ComfyUI,
     InvokeAI) and load them, open the Lab tool that made it, or use it as the input image.
     Drop zones of their own (the image-to-image input) keep working: they handle the drop. -->
<script lang="ts">
	import DescribeButton from './shared/DescribeButton.svelte';
	import {
		itemLabel,
		labToolOf,
		mapName,
		readImageSettings,
		SOURCE_NAMES,
		summaryRows,
		type ImageSettings
	} from '#lib/imageSettings.js';
	import { lab } from '#lib/lab/labState.svelte.js';
	import * as ui from '#lib/lab/ui.js';
	import {
		exploreImage,
		foreignSettings,
		explorePicture,
		notify,
		sendToLab,
		useAsInitImage,
		useSettings
	} from '#lib/stores/ui.svelte.js';
	import { apiErrorMessage } from '#lib/utils/format.js';

	let depth = $state(0);
	/** over a drop zone of its own (the image-to-image input) */
	let overZone = $state(false);
	let reading = $state(false);
	let found = $state<{ name: string; url: string; info: ImageSettings } | null>(null);

	const hasFiles = (e: DragEvent) => !!e.dataTransfer?.types?.includes('Files');

	function close() {
		if (found) URL.revokeObjectURL(found.url);
		found = null;
	}

	async function read(file: File) {
		if (!file.type.startsWith('image/') && !/\.(png|jpe?g|webp)$/i.test(file.name)) {
			notify(`${file.name} isn't an image`, 'error');
			return;
		}
		reading = true;
		try {
			const info = await readImageSettings(file);
			close();
			found = { name: file.name, url: URL.createObjectURL(file), info };
		} catch (e) {
			notify(apiErrorMessage(e), 'error');
		} finally {
			reading = false;
		}
	}

	const params = $derived(found?.info.parameters ?? {});
	const hasParams = $derived(Object.keys(params).length > 0);
	const labTool = $derived(labToolOf(found?.info.lab?.tool));
	const rows = $derived(summaryRows(params));

	function act(fn: () => unknown) {
		const f = found;
		if (!f) return;
		fn();
		close();
	}

	function openInLab() {
		act(() => {
			if (labTool?.tool === 'explore') {
				exploreImage(params, found!.name);
				return;
			}
			if (labTool) lab.tool = labTool.tool;
			sendToLab(params);
		});
	}

	/** a prompt written by Describe (for pictures without their own) */
	let described = $state('');
	$effect(() => {
		void found;
		described = '';
	});

	function exploreAsPicture() {
		const f = found;
		if (!f) return;
		// other apps' model names differ: their prompt and settings, the Lab's model
		let saved: Record<string, unknown> =
			f.info.source === 'gradient' ? params : foreignSettings(params);
		if (described.trim()) saved = { ...saved, prompt: described.trim() };
		void explorePicture(f.url, f.name, saved).finally(() => URL.revokeObjectURL(f.url));
		found = null;
	}

	function useAsInput() {
		const f = found;
		if (!f) return;
		let settings: Record<string, unknown> = hasParams ? params : {};
		if (described.trim()) settings = { ...settings, prompt: described.trim() };
		// keep the object URL until the image is read; close() would revoke it
		void useAsInitImage(f.url, settings).finally(() => URL.revokeObjectURL(f.url));
		found = null;
	}
</script>

<svelte:window
	ondragenter={(e) => {
		if (hasFiles(e)) depth++;
	}}
	ondragleave={(e) => {
		if (hasFiles(e)) depth = Math.max(0, depth - 1);
	}}
	ondragover={(e) => {
		if (!hasFiles(e)) return;
		e.preventDefault(); // allow dropping (else the browser opens the file and leaves the app)
		overZone = !!(e.target as Element | null)?.closest?.('[data-dropzone]');
	}}
	ondrop={(e) => {
		depth = 0;
		if (!hasFiles(e) || e.defaultPrevented) return; // a drop zone of its own took it
		e.preventDefault();
		const file = e.dataTransfer?.files?.[0];
		if (file) void read(file);
	}}
	ondragend={() => (depth = 0)}
	onkeydown={(e) => {
		if (e.key === 'Escape' && found) close();
	}}
/>

{#if (depth > 0 && !overZone) || reading}
	<div
		class="pointer-events-none fixed inset-x-0 top-0 z-50 flex justify-center p-3"
		role="status"
		aria-live="polite"
	>
		<span class="rounded-full bg-indigo-600 px-4 py-2 text-sm text-white shadow-lg">
			{reading ? 'Reading the settings…' : 'Drop an image to read its settings'}
		</span>
	</div>
{/if}

{#if found}
	<div class="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-black/40 p-4">
		<button type="button" class="fixed inset-0 cursor-default" aria-label="Close" onclick={close}
		></button>
		<div
			class="relative mt-10 w-full max-w-2xl space-y-3 rounded-lg bg-white p-4 shadow-xl dark:bg-gray-800"
			role="dialog"
			aria-modal="true"
			aria-labelledby="drop_title"
		>
			<div class="flex gap-4">
				<img
					src={found.url}
					alt=""
					class="h-32 w-32 flex-none rounded border border-gray-200 object-contain dark:border-gray-700"
				/>
				<div class="min-w-0 flex-1">
					<h2 id="drop_title" class="truncate font-medium" title={found.name}>{found.name}</h2>
					<p class="text-sm text-gray-600 dark:text-gray-300">
						{found.info.source ? SOURCE_NAMES[found.info.source] : 'No settings found'}
						{#if found.info.width}· {found.info.width} × {found.info.height}
							{found.info.format}{/if}
					</p>
					{#if found.info.lab}
						<p class="mt-1 text-sm">
							<strong>{labTool?.name ?? found.info.lab.tool}</strong>: {mapName(
								found.info.lab.map
							)}{#if itemLabel(found.info.lab.item)}
								· {itemLabel(found.info.lab.item)}{/if}
						</p>
						{#if found.info.lab.note}<p class="mt-1 text-xs text-gray-600 dark:text-gray-300">
								{found.info.lab.note}
							</p>{/if}
					{/if}
				</div>
			</div>

			{#if rows.length}
				<dl class="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 text-sm">
					{#each rows as [label, value] (label)}
						<dt class="text-gray-500">{label}</dt>
						<dd class="line-clamp-3 break-words" title={value}>{value}</dd>
					{/each}
				</dl>
			{/if}
			{#if found.info.warnings.length}
				<ul class="{ui.noteBox} list-disc space-y-0.5 pl-6 text-xs">
					{#each found.info.warnings as w (w)}<li>{w}</li>{/each}
				</ul>
			{/if}

			{#if !params.prompt}
				<div class="space-y-1">
					<div class="flex items-center justify-between gap-2 text-xs">
						<span class="text-gray-600 dark:text-gray-300"
							>No prompt with this picture: a vision model can write one, for <i>Use as input</i>
							and
							<i>Explore this picture</i>.</span
						>
						<DescribeButton image={() => found?.url ?? null} ondescribed={(t) => (described = t)} />
					</div>
					{#if described}
						<textarea
							class="{ui.input} text-sm"
							rows="3"
							aria-label="Prompt from the description"
							bind:value={described}></textarea>
					{/if}
				</div>
			{/if}

			<div class="flex flex-wrap gap-2 border-t border-gray-200 pt-3 dark:border-gray-700">
				{#if hasParams}
					<button
						type="button"
						class={ui.primaryButton}
						onclick={() => act(() => useSettings(params, true))}>Use settings</button
					>
					<button
						type="button"
						class={ui.secondaryButton}
						onclick={() => act(() => useSettings(params, false))}>With a new seed</button
					>
					<button type="button" class={ui.secondaryButton} onclick={openInLab}
						>{labTool ? `Open in ${labTool.name}` : 'Send to Lab'}</button
					>
				{/if}
				<button type="button" class={ui.secondaryButton} onclick={useAsInput}
					>Use as input image</button
				>
				<button
					type="button"
					class={ui.secondaryButton}
					title="Mark a region and branch it from any step; every pixel outside it stays"
					onclick={exploreAsPicture}>Explore this picture</button
				>
				<button type="button" class="ml-auto text-sm text-gray-500 hover:underline" onclick={close}
					>Close</button
				>
			</div>
		</div>
	</div>
{/if}
