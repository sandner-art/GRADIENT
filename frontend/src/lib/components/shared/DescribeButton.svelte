<!-- frontend/src/lib/components/shared/DescribeButton.svelte -->
<!-- "Describe": a vision model writes a prompt for a picture (one not made in GRADIENT, or
     an input image). Ollama, an OpenAI-compatible server (LM Studio, llama.cpp, vLLM) or a
     local model from the Models tab; the choice is kept across sessions. -->
<script lang="ts">
	import { get, post } from '#lib/apiClient.js';
	import {
		describeSettings as settings,
		type DescribeBackend
	} from '#lib/stores/describe.svelte.js';
	import { notify } from '#lib/stores/ui.svelte.js';
	import { apiErrorMessage } from '#lib/utils/format.js';

	interface Props {
		/** the picture: base64, a data URL or a URL (object URL, API path) */
		image: () => string | null | Promise<string | null>;
		ondescribed: (text: string) => void;
		disabled?: boolean;
		label?: string;
	}
	let { image, ondescribed, disabled = false, label = '✨ Describe' }: Props = $props();

	interface VisionModels {
		local: string[];
		ollama: string[] | null;
		openai: string[] | null;
		backend: 'ollama' | 'openai' | 'local';
		errors: Record<string, string>;
	}
	type Choice = { backend: DescribeBackend | null; model: string | null };

	let models = $state<VisionModels | null>(null);
	let open = $state(false);
	let busy = $state(false);

	const options = $derived.by(() => {
		const out: [string, Choice][] = [['Automatic (settings)', { backend: null, model: null }]];
		for (const m of models?.ollama ?? [])
			out.push([`Ollama · ${m}`, { backend: 'ollama', model: m }]);
		for (const m of models?.openai ?? [])
			out.push([`OpenAI-compatible · ${m}`, { backend: 'openai', model: m }]);
		for (const m of models?.local ?? []) out.push([`Local · ${m}`, { backend: 'local', model: m }]);
		return out;
	});
	const key = (c: Choice) => `${c.backend ?? ''}|${c.model ?? ''}`;

	async function listModels() {
		open = !open;
		if (open && !models)
			try {
				models = await get<VisionModels>('/describe/models');
			} catch (e) {
				notify(apiErrorMessage(e), 'error');
			}
	}

	/** base64 (PNG "iVBOR…", JPEG "/9j/…"), a data URL, or a URL to fetch */
	async function toDataUrl(src: string): Promise<string> {
		if (src.startsWith('data:')) return src;
		const isUrl = /^(blob:|https?:|\/(?!9j\/))/.test(src);
		if (!isUrl) return `data:image/png;base64,${src}`;
		const blob = await (await fetch(src)).blob();
		return new Promise((resolve, reject) => {
			const r = new FileReader();
			r.onload = () => resolve(String(r.result));
			r.onerror = () => reject(r.error);
			r.readAsDataURL(blob);
		});
	}

	async function run() {
		const src = await image();
		if (!src) {
			notify('No picture to describe yet', 'error');
			return;
		}
		busy = true;
		try {
			const res = await post<{ text: string; model: string; performance_ms: number }>('/describe', {
				image_base64: await toDataUrl(src),
				backend: settings.backend,
				model: settings.model,
				style: settings.style
			});
			ondescribed(res.text);
			notify(`Described by ${res.model} in ${(res.performance_ms / 1000).toFixed(1)} s`, 'success');
		} catch (e) {
			notify(apiErrorMessage(e), 'error');
		} finally {
			busy = false;
		}
	}
</script>

<span class="relative inline-flex items-center gap-1">
	<button
		type="button"
		class="rounded border border-gray-300 px-2 py-0.5 text-xs hover:bg-gray-50 disabled:opacity-50 dark:border-gray-600 dark:hover:bg-gray-800"
		disabled={disabled || busy}
		title="A vision model writes a prompt for this picture"
		onclick={run}>{busy ? 'Describing…' : label}</button
	>
	<button
		type="button"
		class="rounded px-1 text-xs text-gray-500 hover:text-gray-800 dark:hover:text-gray-200"
		aria-label="Describe settings"
		aria-expanded={open}
		onclick={listModels}>⚙</button
	>
	{#if open}
		<span
			class="absolute top-full right-0 z-20 mt-1 w-72 space-y-2 rounded border border-gray-200 bg-white p-2 text-xs shadow-lg dark:border-gray-700 dark:bg-gray-900"
		>
			<label class="block"
				>Model
				<select
					class="mt-0.5 block w-full rounded border border-gray-300 bg-white px-1 py-0.5 dark:border-gray-600 dark:bg-gray-800"
					value={key(settings)}
					onchange={(e) => {
						const hit = options.find(([, c]) => key(c) === e.currentTarget.value);
						if (hit) {
							settings.backend = hit[1].backend;
							settings.model = hit[1].model;
						}
					}}
				>
					{#each options as [text, c] (key(c))}<option value={key(c)}>{text}</option>{/each}
				</select>
			</label>
			<label class="block"
				>Write
				<select
					class="mt-0.5 block w-full rounded border border-gray-300 bg-white px-1 py-0.5 dark:border-gray-600 dark:bg-gray-800"
					bind:value={settings.style}
				>
					<option value="prompt">a prompt (sentences)</option>
					<option value="tags">tags (booru-style models)</option>
					<option value="detailed">a detailed description</option>
				</select>
			</label>
			{#if models && Object.keys(models.errors).length}
				<p class="text-gray-500">
					Not reachable: {Object.values(models.errors).join('; ')}. Start Ollama or LM Studio, or
					download SmolVLM2 in the Models tab → Vision.
				</p>
			{/if}
		</span>
	{/if}
</span>
