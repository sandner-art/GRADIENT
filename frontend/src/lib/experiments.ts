// frontend/src/lib/experiments.ts
// Experiments (src/gradient/api/endpoints/experiments.py): a question, its runs, notes and log.
// The active experiment collects every job queued while it is active.

import { apiClient, del, get, patch, post } from '#lib/apiClient.js';

export interface ExperimentInfo {
	uuid: string;
	name: string;
	slug: string;
	question: string;
	notes: string;
	status: 'open' | 'done';
	active: boolean;
	created: string | null;
	updated: string | null;
	/** set on imported experiments: where they came from */
	source: { uuid?: string; exported?: string; gradient?: string } | null;
	runs: number;
	images: number;
	/** its folder (log.jsonl, exports/) */
	folder: string;
}

export interface ExperimentRunInfo {
	run_uuid: string;
	run_type: string;
	status: string;
	start: string | null;
	end: string | null;
	images: number;
	model_id: string | null;
	quantization: string | null;
	prompt: string | null;
}

/** One line of log.jsonl. Job lines carry the timings and the request that queues it again. */
export interface ExperimentLogEntry {
	time: string;
	event: string;
	imported?: boolean;
	[key: string]: unknown;
}

export interface ExperimentFile {
	name: string;
	size: number;
	modified: string | null;
}

export interface ExperimentDetail extends ExperimentInfo {
	run_list: ExperimentRunInfo[];
	log: ExperimentLogEntry[];
	/** files kept with it (scripts' reports, tables, pictures) */
	files: ExperimentFile[];
}

export const listExperiments = () =>
	get<{ items: ExperimentInfo[]; active: string | null; root: string }>('/experiments');

export const getExperiment = (uuid: string) => get<ExperimentDetail>(`/experiments/${uuid}`);

export const createExperiment = (name: string, question = '', activate = true) =>
	post<ExperimentDetail>('/experiments', { name, question, activate });

export const updateExperiment = (
	uuid: string,
	changes: Partial<Pick<ExperimentInfo, 'name' | 'question' | 'notes' | 'status'>>
) => patch<ExperimentDetail>(`/experiments/${uuid}`, changes);

export const activateExperiment = (uuid: string) =>
	post<{ active: string | null }>(`/experiments/${uuid}/activate`, {});

export const deactivateExperiments = () => post<{ active: null }>('/experiments/deactivate', {});

/** Add runs made earlier (or the runs of these images) to an experiment. */
export const addToExperiment = (uuid: string, outputIds: number[] = [], runUuids: string[] = []) =>
	post<{ added: string[] }>(`/experiments/${uuid}/runs`, {
		output_ids: outputIds,
		run_uuids: runUuids
	});

export const removeRun = (uuid: string, runUuid: string) =>
	del<{ removed: string }>(`/experiments/${uuid}/runs/${encodeURIComponent(runUuid)}`);

export const requeueExperiment = (uuid: string) =>
	post<{ queued: string[]; skipped: { label: string | null; why: string }[] }>(
		`/experiments/${uuid}/requeue`,
		{}
	);

export const forgetExperiment = (uuid: string) =>
	del<{ forgotten: string }>(`/experiments/${uuid}`);

/** The download link of the experiment as a zip (with or without its images). */
export const exportUrl = (uuid: string, images: boolean) =>
	`/api/v1/experiments/${uuid}/export?images=${images}`;

export const importExperiment = (file: Blob, activate = false) =>
	apiClient<ExperimentDetail>(`/experiments/import?activate=${activate}`, {
		method: 'POST',
		body: file,
		headers: { 'Content-Type': 'application/zip' }
	});

// ---- reading the log

const num = (v: unknown): number | null => (typeof v === 'number' && isFinite(v) ? v : null);
const str = (v: unknown): string | null => (typeof v === 'string' && v ? v : null);

export function fmtSeconds(s: number | null | undefined): string {
	if (s === null || s === undefined || !isFinite(s)) return '—';
	if (s < 60) return `${s < 10 ? s.toFixed(1) : Math.round(s)} s`;
	const m = Math.floor(s / 60);
	const rest = Math.round(s - m * 60);
	if (m < 60) return `${m} min${rest ? ` ${rest} s` : ''}`;
	return `${Math.floor(m / 60)} h ${m % 60} min`;
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;

/** A log line in words. */
export function describeEntry(e: ExperimentLogEntry): string {
	switch (e.event) {
		case 'created':
			return `Created${str(e.question) ? `: ${e.question}` : ''}`;
		case 'activated':
			return 'Active: new jobs join it';
		case 'deactivated':
			return 'No longer active';
		case 'edited': {
			const what = Object.keys(e)
				.filter((k) => !['time', 'event', 'imported'].includes(k))
				.map((k) =>
					k === 'notes_chars' ? 'notes' : k === 'status' ? `status → ${String(e.status)}` : k
				);
			return `Edited ${what.join(', ') || 'nothing'}`;
		}
		case 'job': {
			const label = str(e.label) ?? str(e.kind) ?? 'job';
			const status = str(e.status) ?? '';
			const parts = [`${label}: ${status}`];
			const images = num(e.images);
			if (images) parts.push(plural(images, 'image'));
			const ran = num(e.ran_s);
			if (ran !== null) parts.push(fmtSeconds(ran));
			const waited = num(e.waited_s);
			if (waited !== null && waited >= 1) parts.push(`waited ${fmtSeconds(waited)}`);
			if (str(e.error)) parts.push(String(e.error));
			return parts.join(' · ');
		}
		case 'runs_added': {
			const runs = Array.isArray(e.runs) ? e.runs.length : 0;
			return `Added ${plural(runs, 'earlier run')}`;
		}
		case 'run_removed':
			return `Removed run ${String(e.run ?? '').slice(0, 8)}`;
		case 'exported':
			return `Exported ${String(e.file ?? '')}${e.images ? '' : ' (without images)'}`;
		case 'imported': {
			const parts = [plural(num(e.runs) ?? 0, 'run'), plural(num(e.images) ?? 0, 'image')];
			const jobs = num(e.jobs_to_queue_again) ?? 0;
			return `Imported: ${parts.join(', ')}; ${plural(jobs, 'job')} can be queued again`;
		}
		case 'queued_again': {
			const jobs = Array.isArray(e.jobs) ? e.jobs.length : 0;
			const skipped = num(e.skipped) ?? 0;
			return `Queued ${plural(jobs, 'job')} again${skipped ? ` (${skipped} skipped)` : ''}`;
		}
		case 'forgotten':
			return 'Deleted (runs and images kept)';
		case 'message':
			return String(e.message ?? '');
		case 'file_added':
			return `Saved ${String(e.file ?? '')}`;
		case 'script_started':
			return `Script ${String(e.script ?? '').replace(/^\w+\./, '')} started`;
		case 'script_finished': {
			const how = e.stopped
				? 'stopped'
				: e.returncode === 0
					? 'finished'
					: `failed (exit ${e.returncode})`;
			const secs = num(e.seconds);
			return `Script ${String(e.script ?? '').replace(/^\w+\./, '')} ${how}${secs !== null ? ` · ${fmtSeconds(secs)}` : ''}`;
		}
		default:
			return e.event;
	}
}

export interface SetupTimes {
	/** "model · quantization" (or the model alone) */
	key: string;
	model: string;
	quantization: string | null;
	jobs: number;
	failed: number;
	images: number;
	/** seconds of all completed jobs */
	total_s: number;
	/** seconds per image (completed jobs) */
	per_image_s: number | null;
	/** the first job of a setup loads the model: shown apart */
	first_s: number | null;
	/** median of the others */
	median_s: number | null;
}

const median = (xs: number[]) => {
	if (!xs.length) return null;
	const s = [...xs].sort((a, b) => a - b);
	const m = Math.floor(s.length / 2);
	return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/** Job times per model and quantization (this experiment's own jobs, not imported ones),
 * in the order they were first used: the "is Q5 faster than the full model" table. */
export function timesBySetup(log: ExperimentLogEntry[]): SetupTimes[] {
	const groups = new Map<
		string,
		{ model: string; quant: string | null; rows: ExperimentLogEntry[] }
	>();
	for (const e of log) {
		if (e.event !== 'job' || e.imported) continue;
		const model = str(e.model_id) ?? 'unknown model';
		const quant = str(e.quantization);
		const key = quant ? `${model} · ${quant}` : model;
		if (!groups.has(key)) groups.set(key, { model, quant, rows: [] });
		groups.get(key)!.rows.push(e);
	}
	return [...groups.entries()].map(([key, g]) => {
		const done = g.rows.filter((e) => e.status === 'completed' && num(e.ran_s) !== null);
		const times = done.map((e) => num(e.ran_s)!);
		const images = done.reduce((n, e) => n + (num(e.images) ?? 0), 0);
		const total = times.reduce((a, b) => a + b, 0);
		return {
			key,
			model: g.model,
			quantization: g.quant,
			jobs: g.rows.length,
			failed: g.rows.filter((e) => e.status === 'failed').length,
			images,
			total_s: total,
			per_image_s: images ? total / images : null,
			first_s: times.length ? times[0] : null,
			median_s: median(times.slice(1))
		};
	});
}

/** The run types of an experiment as "3 renders, 1 XYZ grid". */
export function runSummary(runs: Pick<ExperimentRunInfo, 'run_type'>[]): string {
	const names: Record<string, [string, string]> = {
		text_to_image: ['render', 'renders'],
		image_to_image: ['img2img render', 'img2img renders'],
		xyz_grid: ['XYZ grid', 'XYZ grids'],
		group: ['group', 'groups']
	};
	const counts = new Map<string, number>();
	for (const r of runs) counts.set(r.run_type, (counts.get(r.run_type) ?? 0) + 1);
	return [...counts.entries()]
		.map(([t, n]) => {
			const [one, many] = names[t] ?? [t.replace(/^lab_/, 'Lab ').replace(/_/g, ' '), ''];
			return `${n} ${n === 1 ? one : many || one}`;
		})
		.join(', ');
}
