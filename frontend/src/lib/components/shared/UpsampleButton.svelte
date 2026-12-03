<!-- frontend/src/lib/components/shared/UpsampleButton.svelte -->
<!-- "Upsample": the short prompt rewritten as a detailed one by FLUX.3's prompt upsampler (or
     the model set under upsample.* in the settings); "↶ Short prompt" brings it back. -->
<script lang="ts">
	import { post } from '#lib/apiClient.js';
	import { notify } from '#lib/stores/ui.svelte.js';
	import { apiErrorMessage } from '#lib/utils/format.js';

	interface Props {
		prompt: string;
		onupsampled: (text: string) => void;
		disabled?: boolean;
	}
	let { prompt, onupsampled, disabled = false }: Props = $props();

	let busy = $state(false);
	let short = $state<string | null>(null); // the prompt before upsampling
	let long = $state<string | null>(null); // what the upsampler wrote

	async function run() {
		busy = true;
		try {
			const r = await post<{ prompt: string; model: string; seconds: number }>(
				'/prompts/upsample',
				{ prompt }
			);
			short = prompt;
			long = r.prompt;
			onupsampled(r.prompt);
			notify(`Upsampled by ${r.model} in ${r.seconds.toFixed(1)} s`, 'success');
		} catch (e) {
			notify(apiErrorMessage(e), 'error');
		} finally {
			busy = false;
		}
	}
</script>

<span class="flex items-center gap-2 text-xs">
	{#if short !== null && prompt === long}
		<button
			type="button"
			class="text-gray-600 hover:underline dark:text-gray-300"
			onclick={() => {
				onupsampled(short ?? '');
				short = long = null;
			}}>↶ Short prompt</button
		>
	{/if}
	<button
		type="button"
		class="text-indigo-600 hover:underline disabled:opacity-50 dark:text-indigo-400"
		disabled={disabled || busy || !prompt.trim()}
		title="Rewrite the prompt in detail with FLUX.3's prompt upsampler (Models → Vision), or the model set under upsample.* in the settings. Written for FLUX.3 [klein]; CLIP-based models read only the first 75 tokens."
		onclick={run}>{busy ? 'Upsampling…' : '✨ Upsample'}</button
	>
</span>
