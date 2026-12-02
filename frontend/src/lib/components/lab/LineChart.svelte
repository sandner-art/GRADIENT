<!-- frontend/src/lib/components/lab/LineChart.svelte -->
<!-- One series over x (steps, parameter values): thin line, markers, recessive grid, hover
     readout. Marked points (jumps) get a ring and a label, so they don't rely on colour. -->
<script lang="ts" module>
	export interface ChartPoint {
		x: number;
		y: number;
		/** shown on hover (default: "x: y") */
		label?: string;
		/** highlighted with a ring and a text mark */
		mark?: boolean;
	}
</script>

<script lang="ts">
	interface Props {
		points: ChartPoint[];
		xLabel: string;
		yLabel: string;
		/** y axis from 0 (default) */
		zero?: boolean;
		/** y axis maximum (default: from the data) */
		yMax?: number;
		selected?: number | null;
		onpick?: (index: number) => void;
		/** describes the chart for screen readers */
		description: string;
		markLabel?: string;
	}
	let {
		points,
		xLabel,
		yLabel,
		zero = true,
		yMax,
		selected = null,
		onpick,
		description,
		markLabel = 'jump'
	}: Props = $props();

	const W = 560;
	const H = 200;
	const pad = { l: 48, r: 16, t: 14, b: 36 };
	let hover = $state<number | null>(null);

	const xs = $derived(points.map((p) => p.x));
	const x0 = $derived(Math.min(...xs));
	const x1 = $derived(Math.max(...xs));
	const top = $derived.by(() => {
		const m = yMax ?? Math.max(...points.map((p) => p.y), 1e-9);
		const step = niceStep(m / 4);
		return Math.ceil(m / step) * step;
	});
	const bottom = $derived(zero ? 0 : Math.min(...points.map((p) => p.y)));
	const x = (v: number) => pad.l + ((v - x0) / Math.max(1e-9, x1 - x0)) * (W - pad.l - pad.r);
	const y = (v: number) =>
		pad.t + (1 - (v - bottom) / Math.max(1e-9, top - bottom)) * (H - pad.t - pad.b);

	function niceStep(raw: number): number {
		const p = 10 ** Math.floor(Math.log10(raw || 1));
		const n = raw / p;
		return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * p;
	}
	const ticksY = $derived.by(() => {
		const step = niceStep((top - bottom) / 4);
		const out: number[] = [];
		for (let v = Math.ceil(bottom / step) * step; v <= top + 1e-9; v += step)
			out.push(+v.toPrecision(6));
		return out;
	});
	const fmt = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : +v.toPrecision(3)).toString();
	const path = $derived(
		points.map((p, i) => `${i ? 'L' : 'M'}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join(' ')
	);
	const shown = $derived(hover ?? selected);
</script>

<figure class="space-y-1">
	<div class="relative">
		<svg viewBox="0 0 {W} {H}" class="w-full" role="img" aria-label={description}>
			{#each ticksY as t (t)}
				<line
					x1={pad.l}
					x2={W - pad.r}
					y1={y(t)}
					y2={y(t)}
					class="stroke-gray-200 dark:stroke-gray-700"
					stroke-width="1"
				/>
				<text
					x={pad.l - 6}
					y={y(t) + 3}
					text-anchor="end"
					class="fill-gray-500 text-[10px] dark:fill-gray-400">{fmt(t)}</text
				>
			{/each}
			{#each points as p, i (i)}
				<text
					x={x(p.x)}
					y={H - pad.b + 14}
					text-anchor="middle"
					class="fill-gray-500 text-[10px] dark:fill-gray-400">{fmt(p.x)}</text
				>
			{/each}
			<text
				x={(pad.l + W - pad.r) / 2}
				y={H - 4}
				text-anchor="middle"
				class="fill-gray-500 text-[10px] dark:fill-gray-400">{xLabel}</text
			>
			<text
				x={10}
				y={pad.t + (H - pad.t - pad.b) / 2}
				text-anchor="middle"
				transform="rotate(-90 10 {pad.t + (H - pad.t - pad.b) / 2})"
				class="fill-gray-500 text-[10px] dark:fill-gray-400">{yLabel}</text
			>
			{#if shown !== null && points[shown]}
				<line
					x1={x(points[shown].x)}
					x2={x(points[shown].x)}
					y1={pad.t}
					y2={H - pad.b}
					class="stroke-gray-400 dark:stroke-gray-500"
					stroke-width="1"
					stroke-dasharray="2 3"
				/>
			{/if}
			<path
				d={path}
				fill="none"
				class="stroke-[#2a78d6] dark:stroke-[#3987e5]"
				stroke-width="2"
				stroke-linejoin="round"
			/>
			{#each points as p, i (i)}
				{#if p.mark}
					<circle
						cx={x(p.x)}
						cy={y(p.y)}
						r="8"
						fill="none"
						class="stroke-gray-700 dark:stroke-gray-200"
						stroke-width="1.5"
					/>
					<text
						x={x(p.x)}
						y={y(p.y) - 12}
						text-anchor="middle"
						class="fill-gray-700 text-[10px] dark:fill-gray-200">{markLabel}</text
					>
				{/if}
				<circle
					cx={x(p.x)}
					cy={y(p.y)}
					r={i === selected ? 5 : 4}
					class="fill-[#2a78d6] stroke-white dark:fill-[#3987e5] dark:stroke-gray-800"
					stroke-width="2"
				/>
				<!-- hit target, larger than the mark -->
				<rect
					x={x(p.x) - 14}
					y={pad.t}
					width="28"
					height={H - pad.t - pad.b}
					fill="transparent"
					role="button"
					tabindex="0"
					aria-label={p.label ?? `${fmt(p.x)}: ${fmt(p.y)}`}
					class:cursor-pointer={!!onpick}
					onmouseenter={() => (hover = i)}
					onmouseleave={() => (hover = null)}
					onfocus={() => (hover = i)}
					onblur={() => (hover = null)}
					onclick={() => onpick?.(i)}
					onkeydown={(e) => {
						if (e.key === 'Enter' || e.key === ' ') {
							e.preventDefault();
							onpick?.(i);
						}
					}}
				/>
			{/each}
		</svg>
		{#if shown !== null && points[shown]}
			<div
				class="pointer-events-none absolute top-0 right-0 rounded bg-white/90 px-2 py-1 text-xs text-gray-800 shadow ring-1 ring-gray-200 dark:bg-gray-900/90 dark:text-gray-100 dark:ring-gray-700"
			>
				{points[shown].label ?? `${fmt(points[shown].x)}: ${fmt(points[shown].y)}`}
			</div>
		{/if}
	</div>
</figure>
