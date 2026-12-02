import { describe, expect, it } from 'vitest';
import { lightFromPointer, mapFileUrl, seamlessLabel, shade } from './pbr.js';

const px = (...v: number[]) => new Uint8ClampedArray(v);

describe('lit preview', () => {
	it('puts the light over the pointer, y up', () => {
		const [x, y, z] = lightFromPointer(50, 50, 100, 100);
		expect(x).toBeCloseTo(0);
		expect(y).toBeCloseTo(0);
		expect(z).toBeCloseTo(1);
		const upLeft = lightFromPointer(0, 0, 100, 100);
		expect(upLeft[0]).toBeLessThan(0);
		expect(upLeft[1]).toBeGreaterThan(0);
		expect(Math.hypot(...upLeft)).toBeCloseTo(1);
	});

	it('lights a flat normal fully from above and a tilted one by its angle', () => {
		const color = px(200, 100, 50, 255, 200, 100, 50, 255);
		// flat (0,0,1) and tilted to the right (+x), as OpenGL normal map colours
		const normal = px(128, 128, 255, 255, 218, 128, 218, 255);
		const out = new Uint8ClampedArray(8);
		shade(color, normal, null, out, [0, 0, 1], 0, 1);
		expect(out[0]).toBeGreaterThan(195);
		expect(out[4]).toBeLessThan(160);
		// light from the right: the tilted pixel is the brighter one
		shade(color, normal, null, out, [1, 0, 0], 0, 1);
		expect(out[4]).toBeGreaterThan(out[0]);
		// ambient occlusion darkens
		shade(color, normal, px(255, 0, 0, 255, 64, 0, 0, 255), out, [0, 0, 1], 0.25, 1);
		expect(out[4]).toBeLessThan(out[0] / 2);
	});
});

describe('labels and urls', () => {
	it('describes the wrap axes and escapes file names', () => {
		expect(seamlessLabel({ x: true, y: true })).toBe('Seamless both ways');
		expect(seamlessLabel({ x: false, y: true })).toBe('Seamless top–bottom');
		expect(seamlessLabel({ x: false, y: false })).toBe('Not seamless');
		expect(mapFileUrl('ab', 'a b.png')).toBe('/api/v1/pbr/maps/ab/files/a%20b.png');
	});
});

describe('published networks', () => {
	it('lists the ones not installed, in order', async () => {
		const { missingNets } = await import('./pbr.js');
		const net = (name: string, installed: boolean) => ({
			name,
			label: name,
			size_mb: 1,
			about: '',
			installed
		});
		const models = {
			folder: '',
			models: [],
			default: null,
			source: '',
			available: [net('pbr_net_m', false), net('pbr_net_v3', true)]
		};
		expect(missingNets(models).map((n) => n.name)).toEqual(['pbr_net_m']);
		expect(missingNets(null)).toEqual([]);
	});
});

describe('relight', () => {
	const W = 4;
	const H = 4;
	const fill = (r: number, g: number, b: number, a = 255) => {
		const out = new Uint8ClampedArray(W * H * 4);
		for (let i = 0; i < out.length; i += 4) out.set([r, g, b, a], i);
		return out;
	};
	// a gently tilted normal map and some AO
	const normal = new Uint8ClampedArray(W * H * 4);
	for (let i = 0; i < W * H; i++)
		normal.set([128 + (i % 7) * 9, 128 - (i % 5) * 11, 230, 255], i * 4);
	const ao = fill(180, 180, 180);
	const color = fill(200, 120, 60);

	it('reproduces the plain lit preview with the defaults', async () => {
		const { defaultRelight, lightFromPointer, relight, shade } = await import('./pbr.js');
		for (const picture of [false, true]) {
			const o = defaultRelight(picture, 0.5);
			const dir = lightFromPointer(o.lights[0].x * W, o.lights[0].y * H, W, H, 0.5);
			const a = shade(
				color,
				normal,
				picture ? null : ao,
				new Uint8ClampedArray(W * H * 4),
				dir,
				0.25,
				picture ? 1 : 1.2
			);
			const b = relight(color, normal, { ao }, new Uint8ClampedArray(W * H * 4), W, H, o);
			expect(Array.from(b)).toEqual(Array.from(a));
		}
	});

	it('colours, lamps, flat normals and highlights', async () => {
		const { defaultRelight, relight } = await import('./pbr.js');
		const flat = fill(128, 128, 255);
		const white = fill(200, 200, 200);
		const base = { ...defaultRelight(true), ambient: 0 };
		const red = relight(white, flat, {}, new Uint8ClampedArray(W * H * 4), W, H, {
			...base,
			lights: [{ kind: 'sun', x: 0.5, y: 0.5, height: 1, color: [1, 0, 0], intensity: 1 }]
		});
		expect(red[0]).toBeGreaterThan(150);
		expect(red[1]).toBe(0);
		// a lamp over the top-left corner lights it more than the opposite corner
		const lamp = relight(white, flat, {}, new Uint8ClampedArray(W * H * 4), W, H, {
			...base,
			lights: [{ kind: 'lamp', x: 0, y: 0, height: 0.3, color: [1, 1, 1], intensity: 1 }]
		});
		expect(lamp[0]).toBeGreaterThan(lamp[(W * H - 1) * 4]);
		// normal strength 0 flattens the map: every pixel the same
		const flatRes = relight(white, normal, {}, new Uint8ClampedArray(W * H * 4), W, H, {
			...base,
			normalStrength: 0,
			lights: [{ kind: 'sun', x: 0.2, y: 0.2, height: 0.5, color: [1, 1, 1], intensity: 1 }]
		});
		expect(new Set(Array.from(flatRes).filter((_, i) => i % 4 === 0)).size).toBe(1);
		// specular adds light where the half vector meets the normal
		const sun = {
			kind: 'sun' as const,
			x: 0.5,
			y: 0.5,
			height: 1.5,
			color: [1, 1, 1] as [number, number, number],
			intensity: 1
		};
		const matte = relight(white, flat, {}, new Uint8ClampedArray(W * H * 4), W, H, {
			...base,
			lights: [sun]
		});
		const shiny = relight(white, flat, {}, new Uint8ClampedArray(W * H * 4), W, H, {
			...base,
			lights: [sun],
			specular: 1,
			roughness: 0.3
		});
		expect(shiny[0]).toBeGreaterThan(matte[0]);
	});

	it('converts colours', async () => {
		const { hexToRgb, rgbToHex } = await import('./pbr.js');
		expect(hexToRgb('#ff8000')).toEqual([1, 128 / 255, 0]);
		expect(rgbToHex([1, 0.5, 0])).toBe('#ff8000');
		expect(hexToRgb('nope')).toEqual([1, 1, 1]);
	});
});

describe('tileable relighting', () => {
	it('repeats a lamp across tiled edges without a seam', async () => {
		const { defaultRelight, lampDistance, lampOffset, relight } = await import('./pbr.js');
		// periodic and smooth: the same a period away, the plain offset near the lamp
		expect(lampOffset(0.3 + 2, 2, true)).toBeCloseTo(lampOffset(0.3, 2, true), 9);
		expect(lampOffset(0.01, 2, true)).toBeCloseTo(0.01, 4);
		expect(lampOffset(0.7, 2, false)).toBe(0.7);
		expect(lampDistance(-0.3 + 2, 2, true)).toBeCloseTo(lampDistance(-0.3, 2, true), 9);
		expect(lampDistance(0.01, 2, true)).toBeCloseTo(0.01, 4);
		const W = 32;
		const H = 8;
		const flat = new Uint8ClampedArray(W * H * 4);
		const grey = new Uint8ClampedArray(W * H * 4);
		for (let i = 0; i < W * H; i++) {
			flat.set([128, 128, 255, 255], i * 4);
			grey.set([180, 180, 180, 255], i * 4);
		}
		const lamp = (x: number) => ({
			kind: 'lamp' as const,
			x,
			y: 0.5,
			height: 0.2,
			color: [1, 1, 1] as [number, number, number],
			intensity: 1
		});
		const render = (x: number, tile: boolean) =>
			relight(grey, flat, {}, new Uint8ClampedArray(W * H * 4), W, H, {
				...defaultRelight(true),
				ambient: 0,
				lights: [lamp(x)],
				tile: { x: tile, y: false }
			});
		// moving the lamp one column right = rolling the image one column, across the wrap
		const rolled = (tile: boolean) => {
			const a = render(0.05, tile);
			const b = render(0.05 + 1 / W, tile);
			let worst = 0;
			for (let y = 0; y < H; y++)
				for (let x = 0; x < W; x++) {
					const from = (y * W + ((x - 1 + W) % W)) * 4;
					worst = Math.max(worst, Math.abs(b[(y * W + x) * 4] - a[from]));
				}
			return worst;
		};
		expect(rolled(true)).toBeLessThanOrEqual(1); // seamless: it wraps like the texture
		expect(rolled(false)).toBeGreaterThan(20); // without wrapping, a seam at the edge
	});
});
