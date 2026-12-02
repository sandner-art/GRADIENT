<!-- frontend/src/lib/components/render/MapsPane.svelte -->
<!-- PBR maps of an image: normal, height, AO, albedo, curvature, glow and, with a property
     network, roughness, metallic and the engine packs. A lit preview moves the light with the
     pointer; the set downloads as a ZIP that Unity, HDRP, glTF and Unreal can use. -->
<script lang="ts">
	import { persistPart } from '#lib/stores/persist.svelte.js';
	import { getOutput, imageUrl } from '#lib/gallery/api.js';
	import { canvasPng, downloadBlob } from '#lib/labFiles.js';
	import {
		defaultRelight,
		hexToRgb,
		relight,
		rgbToHex,
		type Light,
		type RelightOptions,
		downloadNet,
		makeMaps,
		mapFileUrl,
		mapOf,
		mapZipUrl,
		missingNets,
		pbrModels,
		seamlessLabel,
		type MapSet,
		type PbrModels,
		type Seamless
	} from '#lib/pbr.js';
	import { explorePicture, notify, useAsInitImage } from '#lib/stores/ui.svelte.js';
	import { apiErrorMessage } from '#lib/utils/format.js';

	let { id }: { id: number | null } = $props();

	const PREVIEW_SIDE = 512;
	let models = $state<PbrModels | null>(null);
	let network = $state('auto'); // a model name, 'auto' or 'classical'
	let networkOnly = $state(false);
	let seamless = $state<Seamless>('auto');
	let detail = $state(0.35);
	let strength = $state(1);
	let busy = $state(false);
	let fetching = $state<string | null>(null); // a network being downloaded
	let sets = $state<Record<number, MapSet>>({});
	let view = $state('lit'); // 'lit' or a map kind
	let litBase = $state<'albedo' | 'picture'>('albedo');
	let opts = $state<RelightOptions>(defaultRelight(false));
	let selected = $state(0); // the light the pointer moves
	let exporting = $state(false);
	const MAX_LIGHTS = 4;
	const LAMP_COLORS: [number, number, number][] = [
		[1, 0.72, 0.45],
		[0.45, 0.65, 1],
		[1, 0.35, 0.55]
	];

	/** the picture holds its own light: no AO and less gain by default (as before) */
	function setBase(base: 'albedo' | 'picture') {
		const before = defaultRelight(litBase === 'picture');
		const after = defaultRelight(base === 'picture');
		if (opts.aoStrength === before.aoStrength) opts.aoStrength = after.aoStrength;
		if (opts.exposure === before.exposure) opts.exposure = after.exposure;
		litBase = base;
	}

	function addLight() {
		if (opts.lights.length >= MAX_LIGHTS) return;
		const color = LAMP_COLORS[(opts.lights.length - 1) % LAMP_COLORS.length];
		opts.lights = [
			...opts.lights,
			{ kind: 'lamp', x: 0.75, y: 0.35, height: 0.6, color, intensity: 0.8 }
		];
		selected = opts.lights.length - 1;
	}

	function removeLight(i: number) {
		if (opts.lights.length <= 1) return;
		opts.lights = opts.lights.filter((_, k) => k !== i);
		selected = Math.min(selected, opts.lights.length - 1);
	}

	const PRESETS: { name: string; make: () => Light[] }[] = [
		{ name: 'One sun (default)', make: () => defaultRelight(false).lights },
		{
			name: 'Warm key, cool rim',
			make: () => [
				{ kind: 'sun', x: 0.25, y: 0.3, height: 0.6, color: [1, 0.85, 0.65], intensity: 0.75 },
				{ kind: 'lamp', x: 0.95, y: 0.2, height: 0.25, color: [0.45, 0.65, 1], intensity: 0.9 }
			]
		},
		{
			name: 'Three-point',
			make: () => [
				{ kind: 'sun', x: 0.25, y: 0.25, height: 0.7, color: [1, 0.95, 0.9], intensity: 0.7 },
				{ kind: 'sun', x: 0.8, y: 0.45, height: 0.9, color: [0.85, 0.9, 1], intensity: 0.3 },
				{ kind: 'lamp', x: 0.5, y: 0.02, height: 0.2, color: [1, 1, 1], intensity: 0.7 }
			]
		},
		{
			name: 'Top light',
			make: () => [{ kind: 'sun', x: 0.5, y: 0.0, height: 1.2, color: [1, 1, 1], intensity: 0.8 }]
		},
		{
			name: 'Red and blue gels',
			make: () => [
				{ kind: 'lamp', x: 0.05, y: 0.4, height: 0.35, color: [1, 0.15, 0.2], intensity: 1 },
				{ kind: 'lamp', x: 0.95, y: 0.4, height: 0.35, color: [0.15, 0.35, 1], intensity: 1 }
			]
		}
	];

	const set = $derived(id === null ? null : (sets[id] ?? null));
	const shownMap = $derived(set && view !== 'lit' ? mapOf(set, view) : undefined);

	$effect(() => {
		pbrModels()
			.then((m) => (models = m))
			.catch(() => (models = { folder: '', models: [], default: null, available: [], source: '' }));
	});

	async function fetchNet(name: string) {
		fetching = name;
		try {
			await downloadNet(name);
			models = await pbrModels();
			notify(`${name} installed`, 'success');
		} catch (e) {
			notify(`Download failed: ${apiErrorMessage(e)}`, 'error');
		} finally {
			fetching = null;
		}
	}

	async function run() {
		if (id === null) return;
		const target = id;
		busy = true;
		try {
			const classical = network === 'classical';
			const marigold = network === 'marigold';
			const result = await makeMaps({
				output_id: target,
				model: classical || marigold ? 'auto' : network,
				method: marigold
					? 'marigold'
					: classical
						? 'classical'
						: networkOnly
							? 'network'
							: 'hybrid',
				seamless,
				detail,
				strength
			});
			sets = { ...sets, [target]: result };
			view = 'lit';
		} catch (e) {
			notify(`Maps failed: ${apiErrorMessage(e)}`, 'error');
		} finally {
			busy = false;
		}
	}

	// ---- lit preview: pixels of the base colour, normal and AO at preview size
	let canvas = $state<HTMLCanvasElement | null>(null);
	let pixels = $state<{
		w: number;
		h: number;
		color: Uint8ClampedArray;
		normal: Uint8ClampedArray;
		ao: Uint8ClampedArray | null;
		roughness: Uint8ClampedArray | null;
		metallic: Uint8ClampedArray | null;
	} | null>(null);

	function load(src: string): Promise<HTMLImageElement> {
		return new Promise((resolve, reject) => {
			const img = new Image();
			img.onload = () => resolve(img);
			img.onerror = () => reject(new Error(`Could not load ${src}`));
			img.src = src;
		});
	}

	function data(img: HTMLImageElement, w: number, h: number): Uint8ClampedArray {
		const c = document.createElement('canvas');
		c.width = w;
		c.height = h;
		const ctx = c.getContext('2d');
		if (!ctx) throw new Error('No canvas');
		ctx.drawImage(img, 0, 0, w, h);
		return ctx.getImageData(0, 0, w, h).data;
	}

	/** colour (albedo or the picture), normal and the other maps at w × h */
	async function loadMaps(s: MapSet, base: 'albedo' | 'picture', w: number, h: number) {
		const normal = mapOf(s, 'normal');
		const albedo = mapOf(s, 'albedo');
		if (!normal || !albedo || id === null) return null;
		const extra = ['ao', 'roughness', 'metallic'].map((k) => mapOf(s, k));
		const [c, n, ...rest] = await Promise.all([
			load(base === 'albedo' ? mapFileUrl(s.set_id, albedo.file) : imageUrl(id)),
			load(mapFileUrl(s.set_id, normal.file)),
			...extra.map((m) => (m ? load(mapFileUrl(s.set_id, m.file)) : Promise.resolve(null)))
		]);
		const [a, r, m] = rest.map((img) => (img ? data(img, w, h) : null));
		return { w, h, color: data(c, w, h), normal: data(n, w, h), ao: a, roughness: r, metallic: m };
	}

	// lights wrap around the edges (a lamp near one side lights the opposite one too), so the
	// relit image tiles; by default as the texture's own seamless axes
	type Wrap = 'auto' | 'off' | 'x' | 'y' | 'xy';
	let wrap = $state<Wrap>('auto');
	const WRAPS: [Wrap, string][] = [
		['auto', 'as the texture'],
		['off', 'off'],
		['x', 'left ↔ right'],
		['y', 'top ↔ bottom'],
		['xy', 'both']
	];
	// the pane's settings and lights stay across restarts
	persistPart(
		'maps.pane',
		() => ({
			network,
			networkOnly,
			seamless,
			detail,
			strength,
			view,
			litBase,
			opts,
			selected,
			wrap
		}),
		(v) => {
			const s = v as Partial<{
				network: string;
				networkOnly: boolean;
				seamless: Seamless;
				detail: number;
				strength: number;
				view: string;
				litBase: 'albedo' | 'picture';
				opts: RelightOptions;
				selected: number;
				wrap: Wrap;
			}> | null;
			if (!s) return;
			if (typeof s.network === 'string') network = s.network;
			if (typeof s.networkOnly === 'boolean') networkOnly = s.networkOnly;
			if (s.seamless) seamless = s.seamless;
			if (typeof s.detail === 'number') detail = s.detail;
			if (typeof s.strength === 'number') strength = s.strength;
			if (typeof s.view === 'string') view = s.view;
			if (s.litBase === 'albedo' || s.litBase === 'picture') litBase = s.litBase;
			if (s.opts && Array.isArray(s.opts.lights)) opts = { ...opts, ...s.opts };
			if (typeof s.selected === 'number') selected = s.selected;
			if (s.wrap) wrap = s.wrap;
		}
	);

	$effect(() => {
		const s = set;
		opts.tile =
			wrap === 'auto'
				? { x: !!s?.seamless.x, y: !!s?.seamless.y }
				: { x: wrap === 'x' || wrap === 'xy', y: wrap === 'y' || wrap === 'xy' };
	});

	$effect(() => {
		pixels = null;
		const s = set;
		const base = litBase;
		if (!s || id === null) return;
		const scale = Math.min(1, PREVIEW_SIDE / Math.max(s.width, s.height));
		const w = Math.max(1, Math.round(s.width * scale));
		const h = Math.max(1, Math.round(s.height * scale));
		let cancelled = false;
		loadMaps(s, base, w, h)
			.then((p) => {
				if (!cancelled) pixels = p;
			})
			.catch((e) => notify(apiErrorMessage(e), 'error'));
		return () => {
			cancelled = true;
		};
	});

	function shadeInto(p: NonNullable<typeof pixels>, out: Uint8ClampedArray) {
		relight(
			p.color,
			p.normal,
			{ ao: p.ao, roughness: p.roughness, metallic: p.metallic },
			out,
			p.w,
			p.h,
			$state.snapshot(opts) as RelightOptions
		);
	}

	function draw() {
		const p = pixels;
		if (!canvas || !p) return;
		canvas.width = p.w;
		canvas.height = p.h;
		const ctx = canvas.getContext('2d');
		if (!ctx) return;
		const out = ctx.createImageData(p.w, p.h);
		shadeInto(p, out.data);
		ctx.putImageData(out, 0, 0);
		// the lights' handles (preview only)
		const r = Math.max(5, Math.round(Math.max(p.w, p.h) / 70));
		opts.lights.forEach((l, i) => {
			ctx.beginPath();
			ctx.arc(l.x * p.w, l.y * p.h, i === selected ? r * 1.4 : r, 0, Math.PI * 2);
			ctx.fillStyle = rgbToHex(l.color);
			ctx.fill();
			ctx.lineWidth = 2;
			ctx.strokeStyle = i === selected ? '#ffffff' : 'rgba(0,0,0,0.6)';
			ctx.stroke();
			if (l.kind === 'sun') {
				ctx.beginPath();
				ctx.arc(l.x * p.w, l.y * p.h, (i === selected ? r * 1.4 : r) + 3, 0, Math.PI * 2);
				ctx.strokeStyle = 'rgba(255,255,255,0.5)';
				ctx.lineWidth = 1;
				ctx.stroke();
			}
		});
	}

	$effect(() => {
		void pixels;
		void canvas;
		void JSON.stringify(opts); // any change of the lights or the maps' values
		void selected;
		draw();
	});

	/** the pointer as shares of the image (the canvas keeps its aspect inside the box) */
	function pointerShare(e: PointerEvent): [number, number] | null {
		if (!canvas || !pixels) return null;
		const box = canvas.getBoundingClientRect();
		const k = Math.min(box.width / pixels.w, box.height / pixels.h);
		const ox = (box.width - pixels.w * k) / 2;
		const oy = (box.height - pixels.h * k) / 2;
		const x = (e.clientX - box.left - ox) / (pixels.w * k);
		const y = (e.clientY - box.top - oy) / (pixels.h * k);
		return [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))];
	}

	function onPointer(e: PointerEvent) {
		const at = pointerShare(e);
		if (!at || !pixels) return;
		const [x, y] = at;
		if (e.type === 'pointerdown') {
			// grab the nearest handle, if the pointer is on one
			const side = Math.max(pixels.w, pixels.h);
			let best = -1;
			let dist = 0.035 * side;
			opts.lights.forEach((l, i) => {
				const d = Math.hypot((l.x - x) * pixels!.w, (l.y - y) * pixels!.h);
				if (d < dist) [best, dist] = [i, d];
			});
			if (best >= 0) {
				selected = best;
				return;
			}
		} else if (e.buttons === 0 && (e.pointerType !== 'mouse' || opts.lights.length > 1)) {
			return; // with several lights, drag them; one light follows the mouse as before
		}
		const l = opts.lights[selected];
		if (l) {
			l.x = x;
			l.y = y;
		}
	}

	/** The relit image at full size, as a PNG carrying its settings. */
	async function renderFull(): Promise<Blob | null> {
		const s = set;
		if (!s) return null;
		const p = await loadMaps(s, litBase, s.width, s.height);
		if (!p) return null;
		const c = document.createElement('canvas');
		c.width = p.w;
		c.height = p.h;
		const ctx = c.getContext('2d');
		if (!ctx) return null;
		const out = ctx.createImageData(p.w, p.h);
		shadeInto(p, out.data);
		ctx.putImageData(out, 0, 0);
		let source: Record<string, unknown> = {};
		try {
			source = (await getOutput(id!)).parameters ?? {};
		} catch {
			/* settings of the source are a bonus */
		}
		return canvasPng(c, {
			...source,
			relight: { base: litBase, ...$state.snapshot(opts), maps_set: s.set_id, model: s.model },
			relit_from: id
		});
	}

	async function exportRelit(to: 'i2i' | 'file' | 'explore') {
		exporting = true;
		try {
			const blob = await renderFull();
			if (!blob) return;
			if (to === 'file') {
				downloadBlob(blob, `gradient_relight_${id}.png`);
				return;
			}
			const url = URL.createObjectURL(blob);
			let params: Record<string, unknown> = {};
			try {
				params = (await getOutput(id!)).parameters ?? {};
			} catch {
				/* no settings: the form keeps its own */
			}
			if (to === 'explore') {
				// the height map goes along: Refocus and Turn use it as depth (white = near)
				const height = set ? mapOf(set, 'height') : undefined;
				await explorePicture(
					url,
					`relit · ${set?.name ?? 'maps'}`,
					params,
					set && height
						? { url: mapFileUrl(set.set_id, height.file), label: 'the height map' }
						: null
				);
				URL.revokeObjectURL(url);
				return;
			}
			await useAsInitImage(url, params, {
				strength: 0.35,
				note: 'Relit image loaded as the input (strength 0.35: the model keeps the new light and makes it look natural)'
			});
			URL.revokeObjectURL(url);
		} catch (e) {
			notify(apiErrorMessage(e), 'error');
		} finally {
			exporting = false;
		}
	}

	function downloadZip(setId: string) {
		const a = document.createElement('a');
		a.href = mapZipUrl(setId);
		a.download = '';
		a.click();
	}

	const fmtDeg = (v: number) => `${Math.round(v)}°`;
</script>

{#if id === null}
	<p class="p-6 text-center text-sm text-gray-500">Render or pick an image to make its maps.</p>
{:else}
	<div class="flex h-full w-full flex-col gap-2 text-xs">
		<div class="flex flex-wrap items-end gap-x-3 gap-y-2">
			<label class="flex flex-col gap-0.5"
				><span class="text-gray-500">Network</span>
				<select
					bind:value={network}
					class="rounded border-gray-300 py-0.5 text-xs dark:bg-gray-800"
				>
					<option value="auto">{models?.default ? `Auto (${models.default})` : 'Auto'}</option>
					{#each models?.models ?? [] as m (m.name)}
						<option value={m.name}>{m.name}</option>
					{/each}
					{#if models?.marigold && (models.marigold.normals.length || models.marigold.intrinsics.length)}
						<option value="marigold"
							>Marigold ({[
								models.marigold.normals.length ? 'normals' : '',
								models.marigold.intrinsics.length ? 'materials' : ''
							]
								.filter(Boolean)
								.join(' + ')})</option
						>
					{/if}
					<option value="classical">Classical (no network)</option>
				</select></label
			>
			{#if network !== 'classical' && network !== 'marigold'}
				<label
					class="flex items-center gap-1"
					title="The network's normals without the picture's fine detail"
					><input type="checkbox" bind:checked={networkOnly} /> Network normals only</label
				>
			{/if}
			<label class="flex flex-col gap-0.5"
				><span class="text-gray-500">Seamless</span>
				<select
					bind:value={seamless}
					class="rounded border-gray-300 py-0.5 text-xs dark:bg-gray-800"
				>
					<option value="auto">As rendered</option>
					<option value="none">Off</option>
					<option value="x">Left–right</option>
					<option value="y">Top–bottom</option>
					<option value="xy">Both ways</option>
				</select></label
			>
			{#if network !== 'classical' && (network === 'marigold' || !networkOnly)}
				<label
					class="flex flex-col gap-0.5"
					title="How much of the picture's fine detail goes into the normals"
					><span class="text-gray-500">Detail {detail.toFixed(2)}</span>
					<input type="range" min="0" max="1" step="0.05" bind:value={detail} class="w-24" /></label
				>
			{/if}
			<label class="flex flex-col gap-0.5"
				><span class="text-gray-500">Strength {strength.toFixed(2)}</span>
				<input
					type="range"
					min="0.25"
					max="4"
					step="0.25"
					bind:value={strength}
					class="w-24"
				/></label
			>
			<button
				type="button"
				class="rounded-md bg-indigo-600 px-3 py-1 text-sm text-white hover:bg-indigo-700 disabled:opacity-50"
				disabled={busy}
				onclick={run}>{busy ? 'Making maps…' : set ? 'Make again' : 'Make maps'}</button
			>
		</div>
		{#if models && network !== 'classical' && missingNets(models).length}
			<div class="flex flex-wrap items-center gap-2 text-gray-500">
				<span
					>{models.models.length
						? 'More networks:'
						: 'No PBR network installed, so maps use the classical method. Download one for learned normals, AO, roughness and metallic:'}</span
				>
				{#each missingNets(models) as net (net.name)}
					<button
						type="button"
						class="rounded-md border border-gray-300 px-2 py-0.5 text-gray-700 hover:bg-gray-50 disabled:opacity-50 dark:border-gray-600 dark:text-gray-200 dark:hover:bg-gray-800"
						title={net.about}
						disabled={fetching !== null}
						onclick={() => fetchNet(net.name)}
						>{fetching === net.name ? 'Downloading…' : `${net.label}, ${net.size_mb} MB`}</button
					>
				{/each}
				<span class="text-xs">from {models.source.replace('https://', '')} (Apache-2.0)</span>
			</div>
		{/if}

		{#if set}
			<div class="flex min-h-0 flex-1 gap-2">
				<div
					class="relative flex min-w-0 flex-1 items-center justify-center rounded bg-gray-100 dark:bg-gray-900"
				>
					{#if view === 'lit'}
						<canvas
							bind:this={canvas}
							class="h-full w-full cursor-crosshair touch-none object-contain"
							aria-label="The {litBase === 'albedo'
								? 'albedo'
								: 'picture'} lit by the normal map; move the pointer to move the light"
							onpointermove={onPointer}
							onpointerdown={onPointer}
						></canvas>
						<div
							class="absolute top-1 left-1 flex items-center gap-2 rounded bg-white/80 px-2 py-1 dark:bg-gray-800/80"
						>
							<div class="inline-flex rounded-md" role="group" aria-label="Lit preview base">
								{#each [['albedo', 'Albedo'], ['picture', 'Picture']] as [v, label], i (v)}
									<button
										type="button"
										class="border border-gray-300 px-2 py-0.5 dark:border-gray-600 {i === 0
											? 'rounded-l-md'
											: '-ml-px rounded-r-md'}"
										class:bg-indigo-600={litBase === v}
										class:text-white={litBase === v}
										aria-pressed={litBase === v}
										onclick={() => setBase(v as 'albedo' | 'picture')}>{label}</button
									>
								{/each}
							</div>
							{#if opts.lights[selected]}
								<label
									class="flex items-center gap-1"
									title="Height of the selected light above the surface"
									>Height <input
										type="range"
										min="0.1"
										max="1.5"
										step="0.05"
										bind:value={opts.lights[selected].height}
										class="w-16"
									/></label
								>
							{/if}
						</div>
					{:else if shownMap}
						<img
							src={mapFileUrl(set.set_id, shownMap.file)}
							alt={shownMap.label}
							class="max-h-full max-w-full object-contain"
						/>
					{/if}
				</div>
				<div class="flex w-40 shrink-0 flex-col gap-1 overflow-y-auto">
					<button
						type="button"
						class="rounded border px-2 py-1 text-left {view === 'lit'
							? 'border-indigo-500 bg-indigo-50 dark:bg-indigo-950'
							: 'border-gray-300 dark:border-gray-600'}"
						aria-pressed={view === 'lit'}
						onclick={() => (view = 'lit')}>Lit preview</button
					>
					{#each set.maps as m (m.kind)}
						<button
							type="button"
							class="flex items-center gap-2 rounded border p-1 text-left {view === m.kind
								? 'border-indigo-500 bg-indigo-50 dark:bg-indigo-950'
								: 'border-gray-300 dark:border-gray-600'}"
							aria-pressed={view === m.kind}
							title={m.file}
							onclick={() => (view = m.kind)}
						>
							<img
								src={mapFileUrl(set.set_id, m.file)}
								alt=""
								class="h-8 w-8 shrink-0 rounded object-cover"
							/>
							<span class="leading-tight">{m.label}</span>
						</button>
					{/each}
				</div>
			</div>
			{#if view === 'lit'}
				<div class="flex flex-wrap items-center gap-x-2 gap-y-1" aria-label="Lights">
					{#each opts.lights as l, i (i)}
						<span
							class="inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 {i === selected
								? 'border-indigo-500 bg-indigo-50 dark:bg-indigo-950'
								: 'border-gray-300 dark:border-gray-600'}"
						>
							<button
								type="button"
								class="inline-flex items-center gap-1"
								aria-pressed={i === selected}
								title="Select: the pointer moves it; drag handles on the preview"
								onclick={() => (selected = i)}
							>
								<span
									class="h-3 w-3 rounded-full ring-1 ring-gray-400"
									style:background-color={rgbToHex(l.color)}
								></span>
								{l.kind === 'sun' ? 'Sun' : 'Lamp'}
								{i + 1}
							</button>
							{#if opts.lights.length > 1}
								<button
									type="button"
									class="text-gray-500 hover:text-red-600"
									aria-label="Remove light {i + 1}"
									onclick={() => removeLight(i)}>✕</button
								>
							{/if}
						</span>
					{/each}
					<button
						type="button"
						class="rounded-md border border-gray-300 px-2 py-0.5 text-gray-700 hover:bg-gray-50 disabled:opacity-50 dark:border-gray-600 dark:text-gray-200 dark:hover:bg-gray-800"
						disabled={opts.lights.length >= MAX_LIGHTS}
						onclick={addLight}>+ Light</button
					>
					<select
						class="rounded-md border border-gray-300 bg-white px-1 py-0.5 text-xs dark:border-gray-600 dark:bg-gray-800"
						aria-label="Light presets"
						value=""
						onchange={(e) => {
							const preset = PRESETS.find((x) => x.name === e.currentTarget.value);
							e.currentTarget.value = '';
							if (preset) {
								opts.lights = preset.make();
								selected = 0;
							}
						}}
					>
						<option value="">Presets…</option>
						{#each PRESETS as pr (pr.name)}<option value={pr.name}>{pr.name}</option>{/each}
					</select>
				</div>
				{#if opts.lights[selected]}
					{@const l = opts.lights[selected]}
					<div class="flex flex-wrap items-center gap-x-3 gap-y-1">
						<div class="inline-flex rounded-md" role="group" aria-label="Light kind">
							{#each [['sun', 'Sun'], ['lamp', 'Lamp']] as [k, label], i (k)}
								<button
									type="button"
									class="border border-gray-300 px-2 py-0.5 dark:border-gray-600 {i === 0
										? 'rounded-l-md'
										: '-ml-px rounded-r-md'}"
									class:bg-indigo-600={l.kind === k}
									class:text-white={l.kind === k}
									aria-pressed={l.kind === k}
									title={k === 'sun'
										? 'Light from a direction, the same everywhere'
										: 'A lamp at a point: nearer places get more light'}
									onclick={() => (l.kind = k as Light['kind'])}>{label}</button
								>
							{/each}
						</div>
						<label class="flex items-center gap-1"
							>Colour <input
								type="color"
								class="h-5 w-7"
								value={rgbToHex(l.color)}
								oninput={(e) => (l.color = hexToRgb(e.currentTarget.value))}
							/></label
						>
						<label class="flex items-center gap-1"
							>Intensity <input
								type="range"
								min="0"
								max="2"
								step="0.05"
								bind:value={l.intensity}
								class="w-20"
							/>
							<span class="w-8 tabular-nums">{l.intensity.toFixed(2)}</span></label
						>
						<label class="flex items-center gap-1"
							>Ambient <input
								type="color"
								class="h-5 w-7"
								value={rgbToHex(opts.ambientColor)}
								oninput={(e) => (opts.ambientColor = hexToRgb(e.currentTarget.value))}
							/>
							<input
								type="range"
								min="0"
								max="1"
								step="0.05"
								bind:value={opts.ambient}
								class="w-16"
								aria-label="Ambient level"
							/></label
						>
					</div>
				{/if}
				<details>
					<summary class="cursor-pointer text-gray-600 dark:text-gray-300"
						>Maps (advanced: how much each map counts)</summary
					>
					<div class="mt-1 grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-3">
						{#each [['normalStrength', 'Normal depth', 0, 2, true, 'Flatten (0) or deepen the normal map'], ['aoStrength', 'AO', 0, 2, !!(set && mapOf(set, 'ao')), 'How much the AO map darkens'], ['specular', 'Specular', 0, 2, true, 'Highlights (0: none, as before)'], ['roughness', 'Roughness', 0.05, 1, !(set && mapOf(set, 'roughness')), 'Used where there is no roughness map'], ['metallic', 'Metallic', 0, 1, !!(set && mapOf(set, 'metallic')), 'Scales the metallic map (0: as before)'], ['exposure', 'Exposure', 0.3, 2.5, true, 'Overall brightness']] as [key, label, min, max, enabled, hint] (key)}
							<label
								class="flex items-center gap-1"
								class:opacity-50={!enabled}
								title={String(hint)}
								><span class="w-20">{label}</span>
								<input
									type="range"
									min={Number(min)}
									max={Number(max)}
									step="0.05"
									disabled={!enabled}
									bind:value={opts[key as 'normalStrength']}
									class="w-20"
								/>
								<span class="w-8 tabular-nums">{opts[key as 'normalStrength'].toFixed(2)}</span
								></label
							>
						{/each}
					</div>
					<button
						type="button"
						class="mt-1 rounded-md border border-gray-300 px-2 py-0.5 text-gray-700 hover:bg-gray-50 disabled:opacity-50 dark:border-gray-600 dark:text-gray-200 dark:hover:bg-gray-800"
						onclick={() => {
							const d = defaultRelight(litBase === 'picture');
							opts = {
								...d,
								lights: opts.lights,
								ambient: opts.ambient,
								ambientColor: opts.ambientColor
							};
						}}>Reset the maps' values</button
					>
				</details>
				<div class="flex flex-wrap items-center gap-2">
					<button
						type="button"
						class="rounded-md border border-gray-300 px-2 py-0.5 text-gray-700 hover:bg-gray-50 disabled:opacity-50 dark:border-gray-600 dark:text-gray-200 dark:hover:bg-gray-800"
						disabled={exporting}
						title="The relit image at full size into image-to-image (strength 0.35), to make the new light look natural"
						onclick={() => exportRelit('i2i')}>Use as input (image-to-image)</button
					>
					<button
						type="button"
						class="rounded-md border border-gray-300 px-2 py-0.5 text-gray-700 hover:bg-gray-50 disabled:opacity-50 dark:border-gray-600 dark:text-gray-200 dark:hover:bg-gray-800"
						disabled={exporting}
						title="The relit image in the Lab's Explorer, its height map as depth: branch it with the structure kept so the new light looks natural, refocus or turn the view by the height"
						onclick={() => exportRelit('explore')}>Explore it</button
					>
					<button
						type="button"
						class="rounded-md border border-gray-300 px-2 py-0.5 text-gray-700 hover:bg-gray-50 disabled:opacity-50 dark:border-gray-600 dark:text-gray-200 dark:hover:bg-gray-800"
						disabled={exporting}
						onclick={() => exportRelit('file')}>Save PNG</button
					>
					<label
						class="flex items-center gap-1"
						title="Lamps wrap around the edges: one near the left edge also lights the right one, so the relit image tiles (suns always do). 'As the texture' follows the set's seamless axes."
						>Lights wrap
						<select
							class="rounded border border-gray-300 bg-white px-1 py-0.5 text-xs dark:border-gray-600 dark:bg-gray-800"
							bind:value={wrap}
						>
							{#each WRAPS as [value, text] (value)}<option {value}
									>{text}{value === 'auto' && set
										? ` (${set.seamless.x || set.seamless.y ? seamlessLabel(set.seamless) : 'none'})`
										: ''}</option
								>{/each}
						</select>
					</label>
					{#if exporting}<span class="text-gray-500">Rendering at full size…</span>{/if}
				</div>
			{/if}
			<div class="flex flex-wrap items-center gap-x-3 gap-y-1 text-gray-500">
				<button
					type="button"
					class="rounded-md border border-gray-300 px-2 py-0.5 text-gray-700 hover:bg-gray-50 dark:border-gray-600 dark:text-gray-200 dark:hover:bg-gray-800"
					onclick={() => set && downloadZip(set.set_id)}>Download ZIP</button
				>
				<span>{set.model ? `${set.model}, ${set.method}` : 'classical'}</span>
				<span>{seamlessLabel(set.seamless)}</span>
				{#if set.light}
					<span title="The key light painted into the picture, as the network estimates it"
						>Painted light {fmtDeg(set.light.azimuth_deg)} azimuth, {fmtDeg(
							set.light.elevation_deg
						)} up</span
					>
				{/if}
				<span>{set.seconds.toFixed(1)} s</span>
			</div>
			{#each set.notes as note (note)}
				<p class="text-amber-700 dark:text-amber-400">{note}</p>
			{/each}
		{:else if !busy}
			<p class="p-4 text-center text-gray-500">
				Normal, height, AO, albedo, curvature and glow from this image; roughness, metallic and the
				Unity, HDRP and glTF packs with a property network. File names follow the Texture Map
				Generator, so the set imports into Unity as its own.
			</p>
		{/if}
	</div>
{/if}
