<!-- frontend/src/lib/components/shared/SizeChips.svelte -->
<!-- Size presets as chips, and "★ Recommended": the sizes the selected model's family was
     trained on (config/resolutions.yaml), shown in colour; presets that are recommended
     are coloured too. -->
<script lang="ts">
	import { recommendedFor, type FamilySizes } from '#lib/resolutions.js';

	interface Props {
		modelId: string | null | undefined;
		width: number;
		height: number;
		onpick: (width: number, height: number) => void;
	}
	let { modelId, width, height, onpick }: Props = $props();

	const PRESETS: [number, number][] = [
		[512, 512],
		[512, 768],
		[768, 512],
		[768, 768],
		[1024, 1024],
		[832, 1216],
		[1216, 832],
		[896, 1152],
		[1152, 896]
	];

	let rec = $state<{ family: string; info: FamilySizes } | null>(null);
	let showRecommended = $state(false);
	$effect(() => {
		const id = modelId;
		void recommendedFor(id).then((r) => {
			if (id === modelId) rec = r;
		});
	});

	const key = (w: number, h: number) => `${w}x${h}`;
	const recommended = $derived(new Set((rec?.info.sizes ?? []).map(([w, h]) => key(w, h))));
	const shown = $derived.by(() => {
		const list = [...PRESETS];
		if (showRecommended)
			for (const [w, h] of rec?.info.sizes ?? [])
				if (!list.some(([a, b]) => a === w && b === h)) list.push([w, h]);
		return list;
	});
	const offSize = $derived(
		rec !== null && rec.info.sizes.length > 0 && !recommended.has(key(width, height))
	);
</script>

<div class="flex flex-wrap items-center gap-1">
	{#each shown as [w, h] (key(w, h))}
		{@const isRec = recommended.has(key(w, h))}
		<button
			type="button"
			class="rounded border px-1.5 py-0.5 text-xs {isRec
				? 'border-emerald-400 bg-emerald-50 text-emerald-900 hover:bg-emerald-100 dark:border-emerald-700 dark:bg-emerald-950 dark:text-emerald-200'
				: 'border-gray-300 hover:bg-gray-100 dark:border-gray-600 dark:hover:bg-gray-700'}"
			class:ring-2={width === w && height === h}
			title={isRec ? `Recommended for ${rec?.info.label}` : undefined}
			onclick={() => onpick(w, h)}>{w}×{h}</button
		>
	{/each}
	{#if rec && rec.info.sizes.length}
		<button
			type="button"
			class="rounded px-1.5 py-0.5 text-xs font-medium text-emerald-700 hover:underline dark:text-emerald-300"
			aria-pressed={showRecommended}
			title={rec.info.note ?? `The sizes ${rec.info.label} was trained on`}
			onclick={() => (showRecommended = !showRecommended)}
			>★ {showRecommended ? 'Fewer' : `Recommended for ${rec.info.label}`}</button
		>
	{/if}
	{#if offSize}
		<span class="text-xs text-amber-700 dark:text-amber-300"
			>{width}×{height} isn't a size {rec?.info.label} was trained on</span
		>
	{/if}
</div>
