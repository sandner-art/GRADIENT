<!-- frontend/src/lib/components/gallery/ScriptRunner.svelte -->
<!-- Pick an experiment script, fill in its parameters, run it (in this experiment or a new one). -->
<script lang="ts">
	import { onMount } from 'svelte';
	import { get } from '#lib/apiClient.js';
	import * as ui from '#lib/lab/ui.js';
	import {
		formDefaults,
		fromForm,
		listScripts,
		visible,
		runScript,
		type ScriptInfo,
		type ScriptRunView
	} from '#lib/scripts.js';
	import { notify } from '#lib/stores/ui.svelte.js';
	import type { LocalModel } from '#lib/types.js';
	import { apiErrorMessage } from '#lib/utils/format.js';

	interface Props {
		/** run in this experiment (null: a new one named after the script) */
		experiment: string | null;
		onstarted?: (run: ScriptRunView) => void;
	}
	let { experiment, onstarted }: Props = $props();

	let scripts = $state<ScriptInfo[]>([]);
	let folder = $state('');
	let chosen = $state('');
	let form = $state<Record<string, string | boolean>>({});
	let models = $state<string[]>([]);
	let loras = $state<string[]>([]);
	let embeddings = $state<string[]>([]);
	let styleNames = $state<string[]>([]);
	let busy = $state(false);
	let error = $state<string | null>(null);

	onMount(async () => {
		try {
			const r = await listScripts();
			scripts = r.scripts;
			folder = r.folder;
			const [d, c, l, e, st] = await Promise.all([
				get<LocalModel[]>('/models/local?type=diffusers'),
				get<LocalModel[]>('/models/local?type=checkpoints'),
				get<LocalModel[]>('/models/local?type=lora'),
				get<LocalModel[]>('/models/local?type=embeddings'),
				get<{ styles: { name: string }[] }>('/styles')
			]);
			models = [...d, ...c].map((m) => m.name);
			loras = l.map((m) => m.name);
			embeddings = e.map((m) => m.name);
			styleNames = st.styles.map((x) => x.name);
		} catch (e) {
			error = apiErrorMessage(e);
		}
	});

	const script = $derived(scripts.find((s) => s.id === chosen) ?? null);
	const optionsFor = (p: ScriptInfo['parameters'][string]): string[] =>
		p.type === 'model'
			? models
			: p.type === 'lora'
				? loras
				: p.type === 'embedding'
					? embeddings
					: p.type === 'style'
						? styleNames
						: (p.options ?? []);
	const pickers = new Set(['model', 'lora', 'embedding', 'style', 'choice']);

	function pick(id: string) {
		chosen = id;
		const s = scripts.find((x) => x.id === id);
		form = s ? formDefaults(s.parameters) : {};
		error = null;
	}

	async function start() {
		if (!script) return;
		busy = true;
		error = null;
		try {
			const run = await runScript(script.id, fromForm(script.parameters, form), experiment);
			notify(`${script.title}: started`, 'success', undefined, 2500);
			onstarted?.(run);
		} catch (e) {
			error = apiErrorMessage(e);
		} finally {
			busy = false;
		}
	}
</script>

<div class="space-y-3 text-sm">
	<div>
		<label class={ui.label} for="script_pick_{experiment ?? 'new'}">Script</label>
		<select
			id="script_pick_{experiment ?? 'new'}"
			class={ui.smallInput}
			value={chosen}
			onchange={(e) => pick(e.currentTarget.value)}
		>
			<option value="">Choose a script…</option>
			{#each scripts as s (s.id)}
				<option value={s.id} disabled={!!s.error}
					>{s.title}{s.source === 'user' ? ' (yours)' : ''}{s.error ? ' — error' : ''}</option
				>
			{/each}
		</select>
		{#if folder}<p class={ui.help}>
				Your own scripts: <code>{folder}</code> (see the user guide; they run with your rights).
			</p>{/if}
	</div>

	{#if script}
		{#if script.description}<p class="whitespace-pre-line {ui.muted}">{script.description}</p>{/if}
		<div class="grid gap-3 sm:grid-cols-2">
			{#each Object.entries(script.parameters).filter( ([, p]) => visible(p, form) ) as [name, p] (name)}
				{@const id = `sp_${experiment ?? 'new'}_${name}`}
				<div class:sm:col-span-2={p.type === 'lines' || p.type === 'text'}>
					{#if p.type === 'bool'}
						<label class="flex items-center gap-2">
							<input
								type="checkbox"
								checked={!!form[name]}
								onchange={(e) => (form[name] = e.currentTarget.checked)}
							/>
							{p.label ?? name}
						</label>
					{:else}
						<label class={ui.label} for={id}>{p.label ?? name}{p.required ? ' *' : ''}</label>
						{#if pickers.has(p.type ?? 'text')}
							<select {id} class={ui.smallInput} bind:value={form[name]}>
								<option value="">{p.required || p.type !== 'choice' ? 'Choose…' : 'Default'}</option
								>
								{#each optionsFor(p) as o (o)}
									<option value={o}>{o}</option>
								{/each}
							</select>
						{:else if p.type === 'lines'}
							<textarea {id} class="{ui.smallInput} min-h-24" bind:value={form[name]}></textarea>
						{:else}
							<input
								{id}
								class={ui.smallInput}
								bind:value={form[name]}
								inputmode={p.type === 'int' || p.type === 'float' ? 'decimal' : undefined}
							/>
						{/if}
					{/if}
					{#if p.help}<p class={ui.help}>{p.help}</p>{/if}
				</div>
			{/each}
		</div>
		{#if error}<div class={ui.errorBox} role="alert">{error}</div>{/if}
		<button type="button" class={ui.primaryButton} disabled={busy} onclick={start}
			>{busy
				? 'Starting…'
				: experiment
					? 'Run in this experiment'
					: 'Run in a new experiment'}</button
		>
	{:else if error}
		<div class={ui.errorBox} role="alert">{error}</div>
	{/if}
</div>
