// frontend/src/lib/experiments.test.ts
import { describe, expect, it } from 'vitest';

import {
	describeEntry,
	exportUrl,
	fmtSeconds,
	runSummary,
	timesBySetup,
	type ExperimentLogEntry
} from './experiments';

const job = (over: Partial<ExperimentLogEntry> & Record<string, unknown>): ExperimentLogEntry => ({
	time: '2026-12-02T08:00:00+00:00',
	event: 'job',
	kind: 'text_to_image',
	label: 'a red fox',
	status: 'completed',
	images: 1,
	...over
});

describe('fmtSeconds', () => {
	it('reads short and long durations', () => {
		expect(fmtSeconds(3.21)).toBe('3.2 s');
		expect(fmtSeconds(42.4)).toBe('42 s');
		expect(fmtSeconds(125)).toBe('2 min 5 s');
		expect(fmtSeconds(120)).toBe('2 min');
		expect(fmtSeconds(3 * 3600 + 7 * 60)).toBe('3 h 7 min');
		expect(fmtSeconds(null)).toBe('—');
	});
});

describe('describeEntry', () => {
	it('describes jobs with their timings and errors', () => {
		expect(describeEntry(job({ ran_s: 12.4, waited_s: 30 }))).toBe(
			'a red fox: completed · 1 image · 12 s · waited 30 s'
		);
		expect(describeEntry(job({ status: 'failed', images: 0, error: 'CUDA OOM' }))).toBe(
			'a red fox: failed · CUDA OOM'
		);
	});
	it('describes bookkeeping events', () => {
		const base = { time: 't' };
		expect(describeEntry({ ...base, event: 'created', question: 'Is Q5 enough?' })).toBe(
			'Created: Is Q5 enough?'
		);
		expect(describeEntry({ ...base, event: 'edited', notes_chars: 12, status: 'done' })).toBe(
			'Edited notes, status → done'
		);
		expect(describeEntry({ ...base, event: 'runs_added', runs: ['a', 'b'] })).toBe(
			'Added 2 earlier runs'
		);
		expect(
			describeEntry({ ...base, event: 'imported', runs: 1, images: 4, jobs_to_queue_again: 1 })
		).toBe('Imported: 1 run, 4 images; 1 job can be queued again');
		expect(describeEntry({ ...base, event: 'queued_again', jobs: ['x'], skipped: 2 })).toBe(
			'Queued 1 job again (2 skipped)'
		);
		expect(describeEntry({ ...base, event: 'something_new' })).toBe('something_new');
	});
});

describe('timesBySetup', () => {
	it('groups job times by model and quantization, first job apart', () => {
		const log = [
			job({ model_id: 'flux3', ran_s: 40 }),
			job({ model_id: 'flux3', ran_s: 10 }),
			job({ model_id: 'flux3', ran_s: 12 }),
			job({ model_id: 'flux3', quantization: 'gguf:Q5_K_M.gguf', ran_s: 30, images: 2 }),
			job({ model_id: 'flux3', quantization: 'gguf:Q5_K_M.gguf', status: 'failed', ran_s: 1 }),
			job({ model_id: 'flux3', ran_s: 99, imported: true }),
			{ time: 't', event: 'activated' }
		];
		const [full, q5] = timesBySetup(log);
		expect(full).toMatchObject({
			key: 'flux3',
			jobs: 3,
			failed: 0,
			images: 3,
			total_s: 62,
			first_s: 40,
			median_s: 11
		});
		expect(full.per_image_s).toBeCloseTo(62 / 3);
		expect(q5).toMatchObject({
			key: 'flux3 · gguf:Q5_K_M.gguf',
			jobs: 2,
			failed: 1,
			images: 2,
			per_image_s: 15,
			first_s: 30,
			median_s: null
		});
	});
});

describe('runSummary and exportUrl', () => {
	it('counts run types in words', () => {
		expect(
			runSummary([
				{ run_type: 'text_to_image' },
				{ run_type: 'text_to_image' },
				{ run_type: 'xyz_grid' },
				{ run_type: 'lab_attention_maps' }
			])
		).toBe('2 renders, 1 XYZ grid, 1 Lab attention maps');
	});
	it('builds the download link', () => {
		expect(exportUrl('abc', false)).toBe('/api/v1/experiments/abc/export?images=false');
	});
});
