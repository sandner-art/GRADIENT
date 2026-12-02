<!-- frontend/src/lib/components/shared/QuantizationSelect.svelte -->
<!-- Precision a model is loaded with (request field `quantization`). Options that can't be
     used for the selected model are shown greyed with the reason (backend not installed,
     needs an NVIDIA GPU, a GGUF made for another model, needs a model folder); a precision
     that doesn't fit a newly selected model is reset to the model default, with a note. -->
<script lang="ts" module>
	import { get } from '#lib/apiClient.js';
	import type { QuantOption } from '#lib/types.js';

	interface QuantInfo {
		options: QuantOption[];
		/** downloaded "For GGUF": renders only with a GGUF file */
		needs_gguf?: boolean;
		/** where GGUF files of its denoiser are published */
		gguf_repos?: string[];
	}
	// a request cache, not UI state
	// eslint-disable-next-line svelte/prefer-svelte-reactivity
	const cache = new Map<string, Promise<QuantInfo>>();
	/** Everything about a model's precisions, fetched once per model (refresh: pass true). */
	export function quantInfo(refresh = false, modelId: string | null = null): Promise<QuantInfo> {
		const key = modelId ?? '';
		if (refresh || !cache.has(key)) {
			const query = modelId ? `?model_id=${encodeURIComponent(modelId)}` : '';
			cache.set(
				key,
				get<QuantInfo>(`/system/quantization${query}`).catch(() => {
					cache.delete(key);
					return { options: [] };
				})
			);
		}
		return cache.get(key)!;
	}
	/** The options (for a model, when given). */
	export function quantOptions(
		refresh = false,
		modelId: string | null = null
	): Promise<QuantOption[]> {
		return quantInfo(refresh, modelId).then((r) => r.options);
	}
</script>

<script lang="ts">
	import * as ui from '#lib/lab/ui.js';
	import GgufPicker from './GgufPicker.svelte';

	interface Props {
		id: string;
		value: string | null | undefined;
		onchange: (value: string | null) => void;
		/** the selected model: options are checked against it */
		modelId?: string | null;
		label?: string;
		/** let the model decide (empty value) */
		allowDefault?: boolean;
	}
	let {
		id,
		value,
		onchange,
		modelId = null,
		label = 'Precision',
		allowDefault = true
	}: Props = $props();

	let options = $state<QuantOption[]>([]);
	let needsGguf = $state(false);
	let ggufRepos = $state<string[]>([]);
	let reread = $state(0); // > 0: fetch the options again (a GGUF may have arrived)
	const hasGguf = $derived(options.some((o) => o.value.startsWith('gguf:') && o.available));
	let resetNote = $state<string | null>(null);

	const base = $derived((value ?? '').replace(/\+text$/, ''));
	const text = $derived((value ?? '').endsWith('+text'));
	const current = $derived(options.find((o) => o.value === base));

	// (re)load for the selected model; a chosen precision that doesn't fit it is reset
	$effect(() => {
		const model = modelId;
		const wanted = base; // also re-check when the value is set from outside (Use settings)
		let stale = false;
		quantInfo(reread > 0, model).then((info) => {
			if (stale) return;
			const opts = info.options;
			options = opts;
			needsGguf = !!info.needs_gguf;
			ggufRepos = info.gguf_repos ?? [];
			const chosen = opts.find((o) => o.value === wanted);
			if (wanted && chosen && !chosen.available && allowDefault) {
				resetNote = `${chosen.label} can't be used for ${model ?? 'this model'} (${chosen.reason}); back to the model default.`;
				onchange(null);
			}
		});
		return () => {
			stale = true;
		};
	});

	function set(next: string, withText: boolean) {
		resetNote = null;
		if (!next) return onchange(null);
		onchange(withText && next !== 'none' ? `${next}+text` : next);
	}
</script>

<div>
	<label for={id} class={ui.label}>{label}</label>
	<select
		{id}
		class={ui.input}
		value={base}
		onfocus={() => needsGguf && !hasGguf && reread++}
		onchange={(e) => set(e.currentTarget.value, text)}
	>
		{#if allowDefault}<option value="">Model default</option>{/if}
		{#each options as o (o.value)}
			<option value={o.value} disabled={!o.available} title={o.reason ?? o.about}
				>{o.label}{o.available ? '' : ` (${o.short ?? 'not available'})`}</option
			>
		{/each}
	</select>
	{#if base && base !== 'none'}
		<label class="mt-1 flex items-center gap-2 text-xs text-gray-600 dark:text-gray-400">
			<input type="checkbox" checked={text} onchange={(e) => set(base, e.currentTarget.checked)} />
			Text encoders too
		</label>
		{#if current?.about}<p class={ui.help}>{current.about}</p>{/if}
	{/if}
	{#if needsGguf && !hasGguf}
		<p class="mt-1 text-xs text-amber-700 dark:text-amber-400">
			This model was downloaded <i>For GGUF</i> (without its denoiser): it renders with a GGUF file, and
			none for it is downloaded yet.
		</p>
	{/if}
	{#if ggufRepos.length && (needsGguf || !hasGguf)}
		<GgufPicker
			repos={ggufRepos}
			onstarted={() => setTimeout(() => quantInfo(true, modelId), 1000)}
		/>
	{/if}
	{#if resetNote}<p class="mt-1 text-xs text-amber-700 dark:text-amber-400" role="status">
			{resetNote}
		</p>{/if}
</div>
