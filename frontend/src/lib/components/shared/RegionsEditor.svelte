<!-- frontend/src/lib/components/shared/RegionsEditor.svelte -->
<!-- Regional prompts: a prompt for a box of the image (SD 1.x/2.x, SDXL). Drag on the frame
     to draw the selected region's box; each region has its colour, prompt and weight. -->
<script lang="ts">
	import type { RegionPrompt } from '#lib/types.js';

	interface Props {
		regions: RegionPrompt[];
		width: number;
		height: number;
		onchange: (regions: RegionPrompt[]) => void;
	}
	let { regions, width, height, onchange }: Props = $props();

	const COLOURS = [
		'#6366f1',
		'#f59e0b',
		'#10b981',
		'#ef4444',
		'#0ea5e9',
		'#d946ef',
		'#84cc16',
		'#f97316'
	];
	const MAX = 8;
	let selected = $state(0);
	let drag: { x: number; y: number } | null = null;
	let frame: SVGSVGElement | undefined = $state();

	const aspect = $derived(Math.max(0.25, Math.min(4, (width || 512) / (height || 512))));
	const W = 240;
	const H = $derived(Math.round(W / aspect));

	function update(i: number, change: Partial<RegionPrompt>) {
		onchange(regions.map((r, j) => (j === i ? { ...r, ...change } : r)));
	}
	function add() {
		if (regions.length >= MAX) return;
		const k = regions.length;
		onchange([...regions, { prompt: '', box: k % 2 ? [0.5, 0, 1, 1] : [0, 0, 0.5, 1], weight: 1 }]);
		selected = k;
	}
	function remove(i: number) {
		onchange(regions.filter((_, j) => j !== i));
		selected = Math.max(0, Math.min(selected, regions.length - 2));
	}
	function at(e: PointerEvent): { x: number; y: number } {
		const r = frame!.getBoundingClientRect();
		return {
			x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
			y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))
		};
	}
	function down(e: PointerEvent) {
		if (!regions.length || !frame) return;
		drag = at(e);
		frame.setPointerCapture(e.pointerId);
	}
	function move(e: PointerEvent) {
		if (!drag) return;
		const p = at(e);
		const box = [
			Math.min(drag.x, p.x),
			Math.min(drag.y, p.y),
			Math.max(drag.x, p.x),
			Math.max(drag.y, p.y)
		].map((v) => Math.round(v * 100) / 100);
		if (box[2] - box[0] >= 0.02 && box[3] - box[1] >= 0.02) update(selected, { box });
	}
	function up() {
		drag = null;
	}
</script>

<div class="space-y-2">
	<div class="flex flex-wrap items-start gap-3">
		<svg
			bind:this={frame}
			width={W}
			height={H}
			viewBox="0 0 {W} {H}"
			class="shrink-0 cursor-crosshair touch-none rounded border border-gray-300 bg-gray-50 select-none dark:border-gray-600 dark:bg-gray-800"
			role="application"
			aria-label="Regions: drag to draw the selected region's box"
			onpointerdown={down}
			onpointermove={move}
			onpointerup={up}
		>
			{#each regions as r, i (i)}
				{@const [x0, y0, x1, y1] = r.box}
				<rect
					x={x0 * W}
					y={y0 * H}
					width={(x1 - x0) * W}
					height={(y1 - y0) * H}
					fill={COLOURS[i]}
					fill-opacity={i === selected ? 0.35 : 0.15}
					stroke={COLOURS[i]}
					stroke-width={i === selected ? 2 : 1}
				/>
				<text x={x0 * W + 4} y={y0 * H + 14} font-size="11" fill={COLOURS[i]}>{i + 1}</text>
			{/each}
		</svg>
		<div class="min-w-48 flex-1 space-y-1.5">
			{#each regions as r, i (i)}
				<div class="flex items-center gap-1.5">
					<button
						type="button"
						class="h-5 w-5 shrink-0 rounded text-[11px] font-semibold text-white"
						style:background-color={COLOURS[i]}
						style:outline={i === selected ? '2px solid currentColor' : 'none'}
						aria-label="Select region {i + 1}"
						aria-pressed={i === selected}
						onclick={() => (selected = i)}>{i + 1}</button
					>
					<input
						class="min-w-0 flex-1 rounded border border-gray-300 px-1.5 py-0.5 text-xs dark:border-gray-600 dark:bg-gray-700"
						placeholder="what is in region {i + 1}"
						aria-label="Prompt of region {i + 1}"
						value={r.prompt}
						onfocus={() => (selected = i)}
						oninput={(e) => update(i, { prompt: e.currentTarget.value })}
					/>
					<input
						type="number"
						min="0.1"
						max="1"
						step="0.1"
						class="w-14 rounded border border-gray-300 px-1 py-0.5 text-xs dark:border-gray-600 dark:bg-gray-700"
						title="How much the region's prompt rules (1 = fully)"
						aria-label="Weight of region {i + 1}"
						value={r.weight ?? 1}
						oninput={(e) => update(i, { weight: Number(e.currentTarget.value) || 1 })}
					/>
					<button
						type="button"
						class="text-xs text-gray-500 hover:text-red-600"
						aria-label="Remove region {i + 1}"
						onclick={() => remove(i)}>✕</button
					>
				</div>
			{/each}
			<button
				type="button"
				class="text-xs text-indigo-600 hover:underline disabled:opacity-50 dark:text-indigo-400"
				disabled={regions.length >= MAX}
				onclick={add}>+ Region</button
			>
		</div>
	</div>
	<p class="text-xs text-gray-500">
		Each region's prompt rules its box (feathered); the main prompt the rest, and the picture stays
		one image. SD 1.x/2.x and SDXL; other models render without them.
	</p>
</div>
