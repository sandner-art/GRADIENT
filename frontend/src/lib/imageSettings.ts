// frontend/src/lib/imageSettings.ts
// Settings inside an image file (POST /images/read-settings): GRADIENT, A1111/Forge,
// ComfyUI, InvokeAI. Lab images also say which tool and map they are.

import { apiClient } from '#lib/apiClient.js';
import type { LabTool } from '#lib/lab/labState.svelte.js';

export interface ImageSettings {
	source: 'gradient' | 'a1111' | 'comfyui' | 'invokeai' | 'json' | null;
	/** GRADIENT request fields (what could be carried over) */
	parameters: Record<string, unknown>;
	/** for Lab images: tool, map, item, info, note */
	lab: {
		tool?: string;
		map?: string;
		item?: Record<string, unknown>;
		info?: Record<string, unknown>;
		note?: string;
	} | null;
	warnings: string[];
	/** A1111: every field of the settings line */
	fields: Record<string, string>;
	/** names of the metadata fields found */
	keys: string[];
	format: string | null;
	width: number | null;
	height: number | null;
}

export const readImageSettings = (file: Blob) =>
	apiClient<ImageSettings>('/images/read-settings', {
		method: 'POST',
		body: file,
		headers: { 'Content-Type': file.type || 'application/octet-stream' }
	});

export const SOURCE_NAMES: Record<string, string> = {
	gradient: 'GRADIENT settings',
	a1111: 'A1111 / Forge settings',
	comfyui: 'ComfyUI workflow',
	invokeai: 'InvokeAI settings',
	json: 'Settings (JSON)'
};

const LAB_TOOLS: Record<string, [LabTool, string]> = {
	taylor: ['taylor', 'Taylor preview'],
	attention: ['attention', 'Attention maps'],
	concept_attention: ['attention', 'Concept attention'],
	token_ablation: ['ablation', 'Token ablation'],
	quantization: ['quantization', 'Quantization check'],
	style_check: ['style', 'Style check'],
	sensitivity: ['maps', 'Maps: sensitivity sweep'],
	variance_map: ['maps', 'Maps: variance'],
	guidance_map: ['maps', 'Maps: guidance'],
	explore_start: ['explore', 'Explorer'],
	explore_map: ['explore', 'Explorer'],
	explore_tokens: ['explore', 'Explorer'],
	explore_branches: ['explore', 'Explorer']
};

/** The Lab tool to open for an image made by `tool` (null: not a Lab image we know). */
export function labToolOf(tool: string | undefined | null): { tool: LabTool; name: string } | null {
	const hit = tool ? LAB_TOOLS[tool] : undefined;
	return hit ? { tool: hit[0], name: hit[1] } : null;
}

/** "magnitude_heatmap" -> "magnitude heatmap", "maps.heatmap" -> "heatmap" */
export const mapName = (map: string | undefined) =>
	(map ?? '').split('.').pop()!.replace(/_png$/, '').replace(/_/g, ' ');

/** The settings worth showing before loading them, in reading order. */
export function summaryRows(p: Record<string, unknown>): [string, string][] {
	const rows: [string, string][] = [];
	const has = (v: unknown) => v !== null && v !== undefined && v !== '';
	const add = (label: string, v: unknown) => {
		if (has(v)) rows.push([label, String(v)]);
	};
	add('Prompt', p.prompt);
	add('Negative', p.negative_prompt);
	add('Model', p.model_id);
	add('Seed', p.seed);
	if (has(p.width) && has(p.height)) rows.push(['Size', `${p.width} × ${p.height}`]);
	add('Steps', p.num_inference_steps);
	if (has(p.guidance_scale))
		rows.push([
			'CFG',
			typeof p.guidance_scale === 'number' ? String(p.guidance_scale) : 'scheduled'
		]);
	add('Sampler', p.scheduler_id);
	const loras = Array.isArray(p.loras) ? (p.loras as { name?: string; weight?: number }[]) : [];
	if (loras.length)
		rows.push([
			'LoRAs',
			loras.map((l) => `${l.name}${l.weight !== undefined ? ` ${l.weight}` : ''}`).join(', ')
		]);
	if (has(p.quantization) && p.quantization !== 'none') add('Quantization', p.quantization);
	add('Strength', p.strength);
	return rows;
}

/** The labels of a Lab image's list item: "word fox", "step 12". */
export function itemLabel(item: Record<string, unknown> | undefined): string {
	if (!item) return '';
	for (const key of ['word', 'concept', 'quantization', 'label', 'style', 'step']) {
		const v = item[key];
		if (v !== undefined && v !== null && v !== '') return `${key} ${v}`;
	}
	return '';
}
