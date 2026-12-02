// frontend/src/lib/stores/experiment.svelte.ts
// The experiments list and which one is active (shared by the header chip, the gallery and its panel).

import { listExperiments, type ExperimentInfo } from '#lib/experiments.js';

export const experiments = $state<{
	items: ExperimentInfo[];
	active: string | null;
	root: string;
	loaded: boolean;
}>({ items: [], active: null, root: '', loaded: false });

export async function refreshExperiments(): Promise<void> {
	const r = await listExperiments();
	experiments.items = r.items;
	experiments.active = r.active;
	experiments.root = r.root;
	experiments.loaded = true;
}

export function activeExperiment(): ExperimentInfo | null {
	return experiments.items.find((e) => e.uuid === experiments.active) ?? null;
}
