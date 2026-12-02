// frontend/src/lib/resolutions.ts
// Recommended render sizes per model family (config/resolutions.yaml via the API).

import { get } from '#lib/apiClient.js';
import type { LocalModel } from '#lib/types.js';

export interface FamilySizes {
	label: string;
	sizes: [number, number][];
	note?: string | null;
}
export interface Resolutions {
	families: Record<string, FamilySizes>;
	match: { pattern: string; family: string }[];
}

let cache: Promise<Resolutions> | null = null;
let models: Promise<LocalModel[]> | null = null;

/** The recommended sizes (fetched once per page; edit the YAML and reload to update). */
export function loadResolutions(): Promise<Resolutions> {
	cache ??= get<Resolutions>('/system/resolutions').catch(() => ({ families: {}, match: [] }));
	return cache;
}

function loadModels(): Promise<LocalModel[]> {
	models ??= Promise.all(
		['diffusers', 'checkpoints'].map((t) =>
			get<LocalModel[]>(`/models/local?type=${t}`).catch((): LocalModel[] => [])
		)
	).then((lists) => lists.flat());
	return models;
}

/** A model's family: the one it was installed with, else guessed from its name. */
export function familyOf(
	modelId: string | null | undefined,
	installed: LocalModel[],
	res: Resolutions
): string | null {
	if (!modelId) return null;
	const known = installed.find((m) => m.name === modelId)?.family ?? null;
	if (known && res.families[known]) return known;
	const name = modelId.toLowerCase();
	for (const m of res.match) {
		try {
			if (new RegExp(m.pattern, 'i').test(name)) return m.family;
		} catch {
			/* a broken pattern in the YAML: skip it */
		}
	}
	return null;
}

/** The family and its sizes for a model (null when unknown). */
export async function recommendedFor(
	modelId: string | null | undefined
): Promise<{ family: string; info: FamilySizes } | null> {
	const [res, installed] = await Promise.all([loadResolutions(), loadModels()]);
	const family = familyOf(modelId, installed, res);
	return family && res.families[family] ? { family, info: res.families[family] } : null;
}
