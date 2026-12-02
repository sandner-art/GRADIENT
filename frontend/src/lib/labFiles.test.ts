// frontend/src/lib/labFiles.test.ts
import { describe, expect, it } from 'vitest';

import { extOf, labFileName, modelShort, slug } from './labFiles';
import { itemLabel, labToolOf, mapName, summaryRows } from './imageSettings';
import { addPngTexts, base64ToBytes, crc32, isPng } from './pngText';

describe('labFileName', () => {
	it('says what the map is and for which render', () => {
		expect(
			labFileName({ tool: 'taylor', map: 'sensitivity', seed: 1234, cfg: 7, model: 'sd15-base' })
		).toBe('gradient_taylor_sensitivity_seed1234_cfg7_sd15-base.png');
		expect(
			labFileName({
				tool: 'attention',
				map: 'overlay',
				item: 'Red Fox!',
				seed: 5,
				model: 'checkpoints/Juggernaut XL v9.safetensors'
			})
		).toBe('gradient_attention_overlay_red-fox_seed5_juggernaut-xl-v9.png');
		expect(labFileName({ tool: 'explore', map: 'branch', item: 3, ext: 'webp' })).toBe(
			'gradient_explore_branch_3.webp'
		);
		expect(labFileName({ tool: 'taylor', map: 'prediction', cfg: 8.4567 })).toBe(
			'gradient_taylor_prediction_cfg8.46.png'
		);
	});
	it('makes safe names', () => {
		expect(slug('  Žluťoučký kůň / <script>  ')).toBe('zlutoucky-kun-script');
		expect(slug('...')).toBe('');
		expect(modelShort('black-forest-labs/FLUX.3-klein')).toBe('flux.3-klein');
		expect(extOf('UklGRiQAAABXRUJQ')).toBe('webp');
		expect(extOf('iVBORw0KGgo')).toBe('png');
	});
});

describe('PNG text chunks', () => {
	// 1×1 PNG
	const tiny =
		'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
	it('crc32 matches zlib', () => {
		expect(crc32(new TextEncoder().encode('IEND'))).toBe(0xae426082);
	});
	it('adds an iTXt chunk before IEND', () => {
		const png = base64ToBytes(tiny);
		const out = addPngTexts(png, { grad_parameters: '{"prompt":"liška"}' });
		expect(isPng(out)).toBe(true);
		const text = new TextDecoder().decode(out);
		expect(text).toContain('iTXtgrad_parameters\0\0\0\0\0{"prompt":"liška"}');
		expect(text.lastIndexOf('IEND')).toBeGreaterThan(text.indexOf('iTXt'));
		expect(out.length).toBe(png.length + 12 + 'grad_parameters'.length + 5 + 19);
		const notPng = new Uint8Array([1, 2, 3]);
		expect(addPngTexts(notPng, { a: 'b' })).toBe(notPng);
	});
});

describe('image settings helpers', () => {
	it('maps Lab tools and names', () => {
		expect(labToolOf('token_ablation')).toEqual({ tool: 'ablation', name: 'Token ablation' });
		expect(labToolOf('explore_branches')?.tool).toBe('explore');
		expect(labToolOf('nope')).toBeNull();
		expect(mapName('magnitude_heatmap')).toBe('magnitude heatmap');
		expect(mapName('maps.heatmap')).toBe('heatmap');
		expect(mapName('tangent_png')).toBe('tangent');
		expect(itemLabel({ word: 'fox', index: 2 })).toBe('word fox');
		expect(itemLabel(undefined)).toBe('');
	});
	it('summarises settings in reading order', () => {
		expect(
			summaryRows({
				prompt: 'a fox',
				negative_prompt: '',
				model_id: 'sd15',
				seed: 0,
				width: 512,
				height: 768,
				guidance_scale: '1:7,10:5',
				loras: [{ name: 'ink', weight: 0.7 }],
				quantization: 'none'
			})
		).toEqual([
			['Prompt', 'a fox'],
			['Model', 'sd15'],
			['Seed', '0'],
			['Size', '512 × 768'],
			['CFG', 'scheduled'],
			['LoRAs', 'ink 0.7']
		]);
	});
});
