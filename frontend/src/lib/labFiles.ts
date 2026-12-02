// frontend/src/lib/labFiles.ts
// File names and downloads for Lab images: say what the map is, for which render.
// The server already writes the settings and the map's meaning into each Lab PNG.

import { addPngTexts, base64ToBytes } from '#lib/pngText.js';

export interface LabFileParts {
	/** the tool: taylor, attention, ablation, concepts, quantization, explore, style */
	tool: string;
	/** what the image is: sensitivity, render, attention, effect, prediction... */
	map: string;
	/** the word, concept, step or variant it belongs to */
	item?: string | number | null;
	seed?: number | null;
	cfg?: number | null;
	model?: string | null;
	ext?: string;
}

/** A safe, readable piece of a file name. */
export function slug(value: string | number, max = 40): string {
	return String(value)
		.normalize('NFKD')
		.replace(/[̀-ͯ]/g, '')
		.toLowerCase()
		.replace(/[^a-z0-9.+-]+/g, '-')
		.replace(/-+/g, '-')
		.replace(/^[-.]+|[-.]+$/g, '')
		.slice(0, max)
		.replace(/[-.]+$/g, '');
}

/** The model's short name: the last part of its id, without the file extension. */
export function modelShort(model: string): string {
	const last = model.replace(/\\/g, '/').split('/').filter(Boolean).pop() ?? model;
	return slug(last.replace(/\.(safetensors|ckpt|gguf|bin|pt|pth)$/i, ''), 32);
}

/** e.g. gradient_taylor_sensitivity_seed1234_cfg7_sd15-base.png */
export function labFileName(p: LabFileParts): string {
	const parts = ['gradient', slug(p.tool, 24), slug(p.map, 32)];
	if (p.item !== null && p.item !== undefined && String(p.item).trim())
		parts.push(slug(p.item, 32));
	if (p.seed !== null && p.seed !== undefined) parts.push(`seed${p.seed}`);
	if (p.cfg !== null && p.cfg !== undefined && Number.isFinite(p.cfg))
		parts.push(`cfg${+p.cfg.toFixed(2)}`);
	if (p.model) parts.push(modelShort(p.model));
	return `${parts.filter(Boolean).join('_')}.${p.ext ?? 'png'}`;
}

/** The extension of a base64 image (Lab thumbnails are WEBP). */
export const extOf = (b64: string) => (b64.startsWith('UklGR') ? 'webp' : 'png');

export function downloadBlob(blob: Blob, name: string): void {
	const url = URL.createObjectURL(blob);
	const a = document.createElement('a');
	a.href = url;
	a.download = name;
	document.body.appendChild(a);
	a.click();
	a.remove();
	setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export function downloadBase64(b64: string, name: string): void {
	const bytes = base64ToBytes(b64);
	downloadBlob(new Blob([bytes as BlobPart], { type: `image/${extOf(b64)}` }), name);
}

/** A canvas as a PNG carrying `grad_parameters` (for images made in the browser). */
export async function canvasPng(
	canvas: HTMLCanvasElement,
	settings: Record<string, unknown>
): Promise<Blob> {
	const blob: Blob | null = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
	if (!blob) throw new Error('The browser could not encode the image');
	const bytes = addPngTexts(new Uint8Array(await blob.arrayBuffer()), {
		grad_parameters: JSON.stringify(settings)
	});
	return new Blob([bytes as BlobPart], { type: 'image/png' });
}
