import { describe, expect, it } from 'vitest';
import {
	apiErrorMessage,
	etaSeconds,
	formatBytes,
	formatDuration,
	plainSchedulerName
} from './format.js';

describe('formatBytes', () => {
	it('formats binary units', () => {
		expect(formatBytes(0)).toBe('0 B');
		expect(formatBytes(1536)).toBe('1.5 KB');
		expect(formatBytes(7.4 * 1024 ** 3)).toBe('7.4 GB');
	});
	it('handles unknown values', () => {
		expect(formatBytes(null)).toBe('?');
		expect(formatBytes(-1)).toBe('?');
	});
});

describe('durations', () => {
	it('formats seconds', () => {
		expect(formatDuration(12)).toBe('12s');
		expect(formatDuration(200)).toBe('3m 20s');
		expect(formatDuration(3900)).toBe('1h 05m');
	});
	it('computes eta', () => {
		expect(etaSeconds(1000, 500, 100)).toBe(5);
		expect(etaSeconds(null, 0, 100)).toBeNull();
	});
});

describe('plainSchedulerName', () => {
	it('accepts only class names', () => {
		expect(plainSchedulerName('LCMScheduler')).toBe('LCMScheduler');
		expect(plainSchedulerName('EulerDiscreteScheduler(timestep_spacing=trailing)')).toBe(
			'EulerDiscreteScheduler(timestep_spacing=trailing)'
		);
		expect(plainSchedulerName('Euler; drop')).toBeNull();
		expect(plainSchedulerName(null)).toBeNull();
	});
});

describe('apiErrorMessage', () => {
	it('says when GRADIENT is not reachable', () => {
		expect(apiErrorMessage({ status: -1, statusText: '', detail: 'Failed to fetch' })).toMatch(
			/No connection to GRADIENT/
		);
	});
	it('formats FastAPI errors', () => {
		expect(apiErrorMessage({ status: 400, statusText: '', detail: 'bad model' })).toBe(
			'Error 400: bad model'
		);
		expect(
			apiErrorMessage({
				status: 422,
				statusText: '',
				detail: [{ loc: ['body', 'base_request', 'width'], msg: 'too small' }]
			})
		).toBe('Invalid request: base_request.width: too small');
		expect(apiErrorMessage(new Error('offline'))).toBe('offline');
	});
});
