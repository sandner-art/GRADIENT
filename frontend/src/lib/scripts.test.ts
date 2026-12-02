// frontend/src/lib/scripts.test.ts
import { describe, expect, it } from 'vitest';

import { describeEntry } from './experiments';
import { duration, formDefaults, fromForm, visible, type ScriptParam } from './scripts';

const params: Record<string, ScriptParam> = {
	model: { type: 'model', required: true },
	prompts: { type: 'lines', default: ['a fox', 'a house'] },
	factors: { type: 'ints', default: [2, 4, 8] },
	cfg: { type: 'float', default: 5 },
	plain: { type: 'bool', default: true },
	note: { type: 'text' }
};

describe('script parameter forms', () => {
	it('shows defaults as form text', () => {
		expect(formDefaults(params)).toEqual({
			model: '',
			prompts: 'a fox\na house',
			factors: '2, 4, 8',
			cfg: '5',
			plain: true,
			note: ''
		});
	});
	it('sends what was filled in, leaving empty fields to the defaults', () => {
		const form = { ...formDefaults(params), model: 'sd15', prompts: 'one\ntwo ', plain: false };
		expect(fromForm(params, form)).toEqual({
			model: 'sd15',
			prompts: ['one', 'two'],
			factors: '2, 4, 8',
			cfg: '5',
			plain: false
		});
	});
	it('shows and sends only the fields that apply', () => {
		const spec: Record<string, ScriptParam> = {
			kind: { type: 'choice', options: ['lora', 'style'], default: 'lora' },
			lora: { type: 'lora', when: { kind: 'lora' } },
			style: { type: 'style', when: { kind: ['style'] } }
		};
		const form = { kind: 'style', lora: 'x.safetensors', style: 'Ink' };
		expect(visible(spec.lora, form)).toBe(false);
		expect(visible(spec.style, form)).toBe(true);
		expect(fromForm(spec, form)).toEqual({ kind: 'style', style: 'Ink' });
	});
	it('reads durations', () => {
		expect(duration(12.4)).toBe('12 s');
		expect(duration(240)).toBe('4 min');
		expect(duration(3900)).toBe('1 h 5 min');
	});
});

describe('script events in the log', () => {
	it('describes them', () => {
		const t = '2026-12-02T10:00:00+00:00';
		expect(describeEntry({ time: t, event: 'message', message: 'halfway' })).toBe('halfway');
		expect(describeEntry({ time: t, event: 'file_added', file: 'report.md' })).toBe(
			'Saved report.md'
		);
		expect(
			describeEntry({ time: t, event: 'script_started', script: 'builtin.linked_noise' })
		).toBe('Script linked_noise started');
		expect(
			describeEntry({
				time: t,
				event: 'script_finished',
				script: 'user.hello',
				returncode: 1,
				seconds: 75
			})
		).toBe('Script hello failed (exit 1) · 1 min 15 s');
	});
});
