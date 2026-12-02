// frontend/src/lib/pbr.ts
// PBR map sets (POST /pbr/maps) and the lit preview: an albedo lit by a normal map, with a
// light the pointer moves. Shading is plain Lambert plus ambient, times AO.

import { get, post } from '#lib/apiClient.js';

export type PbrMethod = 'hybrid' | 'network' | 'classical' | 'marigold';
export type Seamless = 'auto' | 'none' | 'x' | 'y' | 'xy';

export interface PublishedNet {
	name: string;
	label: string;
	size_mb: number;
	about: string;
	installed: boolean;
}

export interface PbrModels {
	folder: string;
	models: { name: string; size_mb: number }[];
	default: string | null;
	/** networks published in `source` (github.com/sandner-art/pbr-experiments) */
	available: PublishedNet[];
	source: string;
	/** Marigold checkpoints in models/vision (normals; intrinsics: albedo, roughness, metallic) */
	marigold?: { normals: string[]; intrinsics: string[] };
}

export interface MapFile {
	kind: string;
	label: string;
	file: string;
	color: boolean;
}

export interface MapSet {
	set_id: string;
	name: string;
	width: number;
	height: number;
	method: PbrMethod;
	model: string | null;
	seamless: { x: boolean; y: boolean };
	maps: MapFile[];
	sidecar: string;
	light: { azimuth_deg: number; elevation_deg: number; direction: number[] } | null;
	height_range_px: number;
	notes: string[];
	seconds: number;
	source_output_id: number | null;
}

export interface MapsRequest {
	output_id?: number;
	image_base64?: string;
	name?: string;
	model?: string;
	method?: PbrMethod;
	seamless?: Seamless;
	detail?: number;
	strength?: number;
}

export const pbrModels = () => get<PbrModels>('/pbr/models');
export const makeMaps = (req: MapsRequest) => post<MapSet>('/pbr/maps', req);
export const downloadNet = (name: string) =>
	post<{ name: string; size_mb: number }>('/pbr/models/download', { name });

/** Published networks that aren't installed yet, best first. */
export function missingNets(models: PbrModels | null): PublishedNet[] {
	return (models?.available ?? []).filter((n) => !n.installed);
}
export const mapFileUrl = (setId: string, file: string) =>
	`/api/v1/pbr/maps/${setId}/files/${encodeURIComponent(file)}`;
export const mapZipUrl = (setId: string) => `/api/v1/pbr/maps/${setId}/zip`;

export function mapOf(set: MapSet, kind: string): MapFile | undefined {
	return set.maps.find((m) => m.kind === kind);
}

/** "Seamless left–right", "Seamless both ways", "Not seamless" */
export function seamlessLabel(s: { x: boolean; y: boolean }): string {
	if (s.x && s.y) return 'Seamless both ways';
	if (s.x) return 'Seamless left–right';
	if (s.y) return 'Seamless top–bottom';
	return 'Not seamless';
}

/** Light direction (unit, x right, y up, z towards the viewer) from a pointer position over an
 *  image of w × h: the light sits over the pointer, `elevation` (0..1) above the surface. */
export function lightFromPointer(
	x: number,
	y: number,
	w: number,
	h: number,
	elevation = 0.5
): [number, number, number] {
	const r = Math.max(w, h) / 2;
	const lx = (x - w / 2) / r;
	const ly = -(y - h / 2) / r; // screen y grows downwards
	const lz = Math.max(0.05, elevation) * 2;
	const n = Math.hypot(lx, ly, lz) || 1;
	return [lx / n, ly / n, lz / n];
}

/** Light a colour image with a normal map (OpenGL: green up), RGBA arrays of the same size.
 *  `ao` (optional) darkens the ambient and direct light alike. Writes into `out`. */
export function shade(
	color: Uint8ClampedArray,
	normal: Uint8ClampedArray,
	ao: Uint8ClampedArray | null,
	out: Uint8ClampedArray,
	light: [number, number, number],
	ambient = 0.25,
	gain = 1.2
): Uint8ClampedArray {
	const [lx, ly, lz] = light;
	for (let i = 0; i < color.length; i += 4) {
		let nx = normal[i] / 127.5 - 1;
		let ny = normal[i + 1] / 127.5 - 1;
		let nz = normal[i + 2] / 127.5 - 1;
		const len = Math.hypot(nx, ny, nz) || 1;
		nx /= len;
		ny /= len;
		nz /= len;
		const lambert = Math.max(0, nx * lx + ny * ly + nz * lz);
		const occ = ao ? ao[i] / 255 : 1;
		const k = (ambient + (1 - ambient) * lambert) * occ * gain;
		out[i] = color[i] * k;
		out[i + 1] = color[i + 1] * k;
		out[i + 2] = color[i + 2] * k;
		out[i + 3] = 255;
	}
	return out;
}

// ---- relighting: several coloured lights over the maps (sun or lamp), AO, specular

export interface Light {
	kind: 'sun' | 'lamp';
	/** where it is over the image, as shares of its width and height (0..1, y down) */
	x: number;
	y: number;
	/** height above the surface: a sun's elevation (0.1..1.5), a lamp's height in half-sides */
	height: number;
	/** linear 0..1 */
	color: [number, number, number];
	intensity: number;
}

export interface RelightOptions {
	lights: Light[];
	ambient: number;
	ambientColor: [number, number, number];
	/** 0: flat, 1: the map, 2: twice as deep */
	normalStrength: number;
	/** 0: no AO, 1: the map */
	aoStrength: number;
	/** 0: no highlights (default) */
	specular: number;
	/** used where there is no roughness map */
	roughness: number;
	/** scales the metallic map (0: not metallic, the default) */
	metallic: number;
	/** overall gain */
	exposure: number;
	/** lamps repeat across these edges, so a seamless texture stays seamless when relit */
	tile?: { x: boolean; y: boolean };
}

/** The lit preview's look: one white sun, ambient 0.25, AO on (albedo) or off (picture). */
export function defaultRelight(fromPicture: boolean, elevation = 0.5): RelightOptions {
	return {
		lights: [{ kind: 'sun', x: 0.3, y: 0.3, height: elevation, color: [1, 1, 1], intensity: 0.75 }],
		ambient: 0.25,
		ambientColor: [1, 1, 1],
		normalStrength: 1,
		aoStrength: fromPicture ? 0 : 1,
		specular: 0,
		roughness: 0.6,
		metallic: 0, // the plain preview ignores metal; raise it with specular
		exposure: fromPicture ? 1 : 1.2
	};
}

/** "#ff8800" → [1, 0.53, 0] and back */
export function hexToRgb(hex: string): [number, number, number] {
	const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
	if (!m) return [1, 1, 1];
	const n = parseInt(m[1], 16);
	return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
export const rgbToHex = (c: [number, number, number]) =>
	'#' +
	c
		.map((v) =>
			Math.round(Math.max(0, Math.min(1, v)) * 255)
				.toString(16)
				.padStart(2, '0')
		)
		.join('');

/** Offset from a pixel to a lamp along one axis, in the relight's units. Across a tiled
 *  axis it is periodic and smooth, (P/2π)·sin(2π·d/P): the same as d near the lamp, and the
 *  lamp repeats on every tile with no crease. */
export function lampOffset(d: number, period: number, tiled: boolean): number {
	return tiled ? (period / (2 * Math.PI)) * Math.sin((2 * Math.PI * d) / period) : d;
}

/** Distance to the lamp along one axis for its falloff: across a tiled axis the chord
 *  (P/π)·|sin(π·d/P)|, periodic and the same as |d| near the lamp. */
export function lampDistance(d: number, period: number, tiled: boolean): number {
	return tiled ? (period / Math.PI) * Math.abs(Math.sin((Math.PI * d) / period)) : Math.abs(d);
}

/** Light a colour image with its maps (RGBA arrays of w × h; normal: OpenGL, green up).
 *  Diffuse: colour × (ambient + Σ lights · max(0, N·L)) × AO; specular: Blinn-Phong with
 *  the roughness and metallic maps (or constants). With defaultRelight() it is shade(). */
export function relight(
	color: Uint8ClampedArray,
	normal: Uint8ClampedArray,
	maps: {
		ao?: Uint8ClampedArray | null;
		roughness?: Uint8ClampedArray | null;
		metallic?: Uint8ClampedArray | null;
	},
	out: Uint8ClampedArray,
	w: number,
	h: number,
	o: RelightOptions
): Uint8ClampedArray {
	const r = Math.max(w, h) / 2;
	const suns = o.lights
		.filter((l) => l.kind === 'sun')
		.map((l) => ({ dir: lightFromPointer(l.x * w, l.y * h, w, h, l.height), l }));
	const lamps = o.lights
		.filter((l) => l.kind === 'lamp')
		.map((l) => ({ px: (l.x * w - w / 2) / r, py: -(l.y * h - h / 2) / r, pz: l.height, l }));
	const [ar, ag, ab] = o.ambientColor.map((v) => v * o.ambient);
	const ao = maps.ao ?? null;
	const rough = maps.roughness ?? null;
	const metal = maps.metallic ?? null;
	const ns = o.normalStrength;
	const tileX = !!o.tile?.x;
	const tileY = !!o.tile?.y;
	for (let y = 0, i = 0; y < h; y++) {
		for (let x = 0; x < w; x++, i += 4) {
			let nx = (normal[i] / 127.5 - 1) * ns;
			let ny = (normal[i + 1] / 127.5 - 1) * ns;
			let nz = ns === 1 ? normal[i + 2] / 127.5 - 1 : 1 - ns + ns * (normal[i + 2] / 127.5 - 1);
			const len = Math.hypot(nx, ny, nz) || 1;
			nx /= len;
			ny /= len;
			nz /= len;
			const occ = ao ? 1 - o.aoStrength * (1 - ao[i] / 255) : 1;
			const m = metal ? (metal[i] / 255) * o.metallic : 0;
			const cr = color[i] / 255;
			const cg = color[i + 1] / 255;
			const cb = color[i + 2] / 255;
			let dr = ar;
			let dg = ag;
			let db = ab;
			let sr = 0;
			let sg = 0;
			let sb = 0;
			const doSpec = o.specular > 0;
			let shininess = 0;
			let f0r = 0;
			let f0g = 0;
			let f0b = 0;
			if (doSpec) {
				const rr = rough ? rough[i] / 255 : o.roughness;
				shininess = Math.min(512, Math.max(1, 2 / Math.max(0.0025, rr * rr * rr * rr) - 2));
				f0r = 0.04 + (cr - 0.04) * m;
				f0g = 0.04 + (cg - 0.04) * m;
				f0b = 0.04 + (cb - 0.04) * m;
			}
			const light = (lx: number, ly: number, lz: number, l: Light, att: number) => {
				const lambert = nx * lx + ny * ly + nz * lz;
				if (lambert <= 0) return;
				const k = lambert * l.intensity * att;
				dr += k * l.color[0];
				dg += k * l.color[1];
				db += k * l.color[2];
				if (doSpec) {
					// half vector with the viewer at +z
					const hx = lx;
					const hy = ly;
					const hz = lz + 1;
					const hl = Math.hypot(hx, hy, hz) || 1;
					const nh = Math.max(0, (nx * hx + ny * hy + nz * hz) / hl);
					const s = o.specular * ((shininess + 8) / 25.13) * Math.pow(nh, shininess) * k;
					sr += s * l.color[0] * f0r;
					sg += s * l.color[1] * f0g;
					sb += s * l.color[2] * f0b;
				}
			};
			for (const s of suns) light(s.dir[0], s.dir[1], s.dir[2], s.l, 1);
			if (lamps.length) {
				const qx = (x + 0.5 - w / 2) / r;
				const qy = -(y + 0.5 - h / 2) / r;
				for (const p of lamps) {
					const dx = p.px - qx;
					const dy = p.py - qy;
					const vx = lampOffset(dx, w / r, tileX);
					const vy = lampOffset(dy, h / r, tileY);
					const vz = p.pz;
					const len = Math.hypot(vx, vy, vz) || 1;
					const cx = lampDistance(dx, w / r, tileX);
					const cy = lampDistance(dy, h / r, tileY);
					const d2 = cx * cx + cy * cy + vz * vz;
					light(vx / len, vy / len, vz / len, p.l, 1 / (1 + d2));
				}
			}
			const kd = (1 - m) * occ * o.exposure;
			const ks = occ * o.exposure * 255;
			out[i] = color[i] * dr * kd + sr * ks;
			out[i + 1] = color[i + 1] * dg * kd + sg * ks;
			out[i + 2] = color[i + 2] * db * kd + sb * ks;
			out[i + 3] = 255;
		}
	}
	return out;
}
