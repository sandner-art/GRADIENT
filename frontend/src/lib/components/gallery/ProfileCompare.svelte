<!-- frontend/src/lib/components/gallery/ProfileCompare.svelte -->
<!-- Profile cards side by side: the model, LoRA, embedding and style profiles of any
     experiments (their profile.json), one column each. -->
<script lang="ts">
	import { get } from '#lib/apiClient.js';
	import { apiErrorMessage } from '#lib/utils/format.js';
	import * as ui from '#lib/lab/ui.js';

	type Card = Record<string, unknown>;
	interface Profile {
		uuid: string;
		name: string;
		updated: string;
		kind: 'model' | 'adapter';
		card: Card;
	}

	let profiles = $state<Profile[]>([]);
	let picked = $state<string[]>([]);
	let error = $state<string | null>(null);
	let loaded = $state(false);

	export async function load() {
		try {
			profiles = await get<Profile[]>('/experiments/profiles');
			if (!picked.length) picked = profiles.slice(0, 3).map((p) => p.uuid);
			error = null;
		} catch (e) {
			error = apiErrorMessage(e);
		}
		loaded = true;
	}
	$effect(() => {
		void load();
	});

	const num = (v: unknown, digits = 2) =>
		typeof v === 'number' && Number.isFinite(v) ? Number(v.toFixed(digits)).toString() : '—';
	const range = (v: unknown) =>
		Array.isArray(v) && v.length === 2 ? `${num(v[0])}–${num(v[1])}` : '—';
	const pct = (v: unknown) => (typeof v === 'number' ? `${Math.round(v * 100)} %` : '—');

	/** rows: label, which cards have it, how to show it */
	const ROWS: [string, 'model' | 'adapter' | 'both', (c: Card) => string][] = [
		[
			'Model',
			'both',
			(c) => String(c.model ?? '—') + (c.quantization ? ` · ${c.quantization}` : '')
		],
		['Profiled', 'adapter', (c) => `${c.kind ?? ''} ${c.name ?? ''}`.trim() || '—'],
		[
			'Settings',
			'model',
			(c) =>
				`${c.size ?? '?'} px · ${c.steps ?? '?'} steps · CFG ${num(c.cfg)} · seed ${c.seed ?? '?'}`
		],
		['CFG: stable', 'model', (c) => range(c.cfg_stable)],
		['CFG: best adherence', 'model', (c) => range(c.cfg_adherence)],
		[
			'CFG: jumps',
			'model',
			(c) => Object.keys((c.cfg_jumps as Record<string, unknown>) ?? {}).join(', ') || 'none'
		],
		[
			'Steps: enough',
			'model',
			(c) => {
				const s = c.steps_enough as { median?: number; max?: number } | undefined;
				return s ? `${num(s.median, 0)} (worst ${num(s.max, 0)})` : '—';
			}
		],
		['Settles: half by', 'model', (c) => pct(c.settle_share)],
		['Variety across seeds', 'both', (c) => num(c.variety_spread ?? c.variety)],
		['Prompt adherence', 'model', (c) => num(c.adherence)],
		['Guidance acts early', 'model', (c) => pct(c.guidance_early)],
		['Working range', 'adapter', (c) => String(c.working_range ?? '—')],
		['Kicks in at', 'adapter', (c) => num(c.kicks_in)],
		['Loses the prompt from', 'adapter', (c) => num(c.loses_prompt_from)],
		[
			'Effect at the usual strength',
			'adapter',
			(c) => `${num(c.effect_at_reference)} (at ${num(c.reference)})`
		],
		['Acts beyond its subject', 'adapter', (c) => pct(c.leakage)],
		['Without the trigger word', 'adapter', (c) => pct(c.trigger_share)],
		['Content kept', 'adapter', (c) => pct(c.content_kept_at_reference)]
	];

	const chosen = $derived(profiles.filter((p) => picked.includes(p.uuid)));
	const rows = $derived(
		ROWS.filter(([, kind]) => kind === 'both' || chosen.some((p) => p.kind === kind))
	);
	const toggle = (uuid: string) =>
		(picked = picked.includes(uuid)
			? picked.filter((u) => u !== uuid)
			: [...picked, uuid].slice(-4));
</script>

<div class="space-y-3">
	{#if error}<div class={ui.errorBox} role="alert">{error}</div>{/if}
	{#if loaded && !profiles.length}
		<p class={ui.help}>
			No profiles yet: run <i>Model profile</i> or <i>LoRA, embedding or style profile</i> (Run a script…)
			and their cards show here.
		</p>
	{:else}
		<div class="flex flex-wrap gap-1.5 text-xs">
			{#each profiles as p (p.uuid)}
				<label
					class="inline-flex items-center gap-1 rounded border border-gray-200 px-1.5 py-0.5 dark:border-gray-700"
				>
					<input
						type="checkbox"
						checked={picked.includes(p.uuid)}
						onchange={() => toggle(p.uuid)}
					/>
					{p.name}
					<span class="text-gray-500"
						>{p.kind === 'model' ? 'model' : String(p.card.kind ?? 'adapter')}</span
					>
				</label>
			{/each}
		</div>
		{#if chosen.length}
			<div class="overflow-x-auto">
				<table class="w-full text-xs" aria-label="Profile cards side by side">
					<thead>
						<tr class="border-b border-gray-200 text-left dark:border-gray-700">
							<th class="py-1 pr-3 font-medium text-gray-500"></th>
							{#each chosen as p (p.uuid)}
								<th class="py-1 pr-3 font-semibold">{p.name}</th>
							{/each}
						</tr>
					</thead>
					<tbody>
						{#each rows as [label, , show] (label)}
							{@const values = chosen.map((p) => show(p.card))}
							<tr class="border-b border-gray-100 dark:border-gray-800">
								<td class="py-1 pr-3 text-gray-500">{label}</td>
								{#each values as v, i (i)}
									<td
										class="py-1 pr-3 {values.some((x) => x !== values[0])
											? 'font-medium text-indigo-700 dark:text-indigo-300'
											: ''}">{v}</td
									>
								{/each}
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
			<p class={ui.help}>
				Values that differ between the columns are coloured. Up to four columns.
			</p>
		{/if}
	{/if}
</div>
