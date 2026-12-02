// frontend/src/lib/lab/panorama.test.ts
import { describe, expect, it } from 'vitest';
import { emptyPanorama, placedBounds } from './panorama.js';

describe('panorama bounds', () => {
	it('starts with the first view and grows to the right, left and down', () => {
		const p = emptyPanorama();
		expect(placedBounds(p, 512, 384)).toEqual({ ox: 0, oy: 0, width: 512, height: 384 });
		const placed = { ...p, image: 'x', width: 512, height: 384 };
		expect(placedBounds({ ...placed, fx: 128 }, 512, 384)).toEqual({
			ox: 0,
			oy: 0,
			width: 640,
			height: 384
		});
		expect(placedBounds({ ...placed, fx: -128, fy: 64 }, 512, 384)).toEqual({
			ox: -128,
			oy: 0,
			width: 640,
			height: 448
		});
	});
});
