// frontend/src/lib/scripts.ts
// Experiment scripts (GET /scripts, POST /scripts/{id}/run, /scripts/runs): Python files that
// drive GRADIENT over its API inside an experiment. See gradient/experiments/runner.py.

import { get, post } from '#lib/apiClient.js';

export type ParamType =
	| 'text'
	| 'lines'
	| 'int'
	| 'float'
	| 'bool'
	| 'ints'
	| 'floats'
	| 'choice'
	| 'model'
	| 'lora'
	| 'embedding'
	| 'style';

export interface ScriptParam {
	type?: ParamType;
	label?: string;
	default?: unknown;
	help?: string;
	min?: number;
	max?: number;
	options?: string[];
	required?: boolean;
	/** show only when another parameter has this value (or one of these) */
	when?: Record<string, unknown>;
}

export interface ScriptInfo {
	id: string;
	name: string;
	source: 'builtin' | 'user';
	path: string;
	title: string;
	description: string;
	parameters: Record<string, ScriptParam>;
	error: string | null;
}

export interface ScriptRunView {
	id: string;
	script: string;
	title: string;
	experiment: string;
	params: Record<string, unknown>;
	status: 'running' | 'done' | 'failed' | 'stopped';
	returncode: number | null;
	started: string;
	seconds: number;
	log_file: string;
	tail: string[];
	/** GPU, RAM and versions it runs on, in one line */
	machine?: string | null;
	/** when it ended: time, renders, peak memory (GB) */
	stats?: RunStats | null;
	/** its run-info file among the experiment's files */
	info_file?: string | null;
}

export interface RunStats {
	seconds: number;
	renders?: number;
	seconds_per_render?: number;
	gpu_used_gb?: number;
	torch_allocated_gb?: number;
	torch_reserved_gb?: number;
	server_ram_gb?: number;
	script_ram_gb?: number;
	ram_free_min_gb?: number;
	finished?: string;
}

/** A run's stats in one line: renders, time per render, peak VRAM and RAM. */
export function statsLine(s: RunStats): string {
	const parts: string[] = [];
	if (s.renders) parts.push(`${s.renders} renders (${s.seconds_per_render ?? '?'} s each)`);
	if (s.gpu_used_gb !== undefined)
		parts.push(
			`peak VRAM ${s.gpu_used_gb} GB` +
				(s.torch_allocated_gb !== undefined ? ` (PyTorch ${s.torch_allocated_gb})` : '')
		);
	if (s.server_ram_gb !== undefined) parts.push(`RAM ${s.server_ram_gb} GB`);
	if (s.ram_free_min_gb !== undefined) parts.push(`${s.ram_free_min_gb} GB RAM left at least`);
	return parts.join(' · ');
}

export const listScripts = () => get<{ scripts: ScriptInfo[]; folder: string }>('/scripts');

export const runScript = (id: string, params: Record<string, unknown>, experiment: string | null) =>
	post<ScriptRunView>(`/scripts/${encodeURIComponent(id)}/run`, { params, experiment });

export const listRuns = (experiment?: string) =>
	get<{ runs: ScriptRunView[] }>(
		`/scripts/runs${experiment ? `?experiment=${encodeURIComponent(experiment)}` : ''}`
	);

export const stopRun = (id: string) => post<ScriptRunView>(`/scripts/runs/${id}/stop`, {});

export const fileUrl = (experiment: string, name: string) =>
	`/api/v1/experiments/${experiment}/files/${encodeURIComponent(name)}`;

/** A parameter's value as the form shows it (lists as text). */
export function toForm(p: ScriptParam, value: unknown): string | boolean {
	const t = p.type ?? 'text';
	if (t === 'bool') return Boolean(value);
	if (value === null || value === undefined) return '';
	if (t === 'lines') return Array.isArray(value) ? value.join('\n') : String(value);
	if (t === 'ints' || t === 'floats')
		return Array.isArray(value) ? value.join(', ') : String(value);
	return String(value);
}

/** The form's values for every parameter (defaults filled in). */
export function formDefaults(
	params: Record<string, ScriptParam>
): Record<string, string | boolean> {
	return Object.fromEntries(Object.entries(params).map(([k, p]) => [k, toForm(p, p.default)]));
}

/** Whether a parameter applies, given the others (its `when`). */
export function visible(p: ScriptParam, form: Record<string, string | boolean>): boolean {
	if (!p.when) return true;
	return Object.entries(p.when).every(([other, want]) => {
		const have = String(form[other]);
		return Array.isArray(want) ? want.map(String).includes(have) : String(want) === have;
	});
}

/** What to send: empty fields and fields that don't apply are left out (defaults apply). */
export function fromForm(
	params: Record<string, ScriptParam>,
	form: Record<string, string | boolean>
): Record<string, unknown> {
	const out: Record<string, unknown> = {};
	for (const [k, p] of Object.entries(params)) {
		const v = form[k];
		if (v === undefined || !visible(p, form)) continue;
		if (p.type === 'bool') {
			out[k] = Boolean(v);
			continue;
		}
		const text = String(v).trim();
		if (text === '') continue;
		out[k] = p.type === 'lines' ? text.split('\n') : text; // the server converts and checks
	}
	return out;
}

/** "12 s", "4 min", "1 h 5 min" */
export function duration(seconds: number): string {
	if (seconds < 60) return `${Math.round(seconds)} s`;
	const m = Math.round(seconds / 60);
	return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}
