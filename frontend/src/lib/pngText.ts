// frontend/src/lib/pngText.ts
// Text chunks for PNGs made in the browser (e.g. the Taylor preview canvas), so a downloaded
// image carries its settings like the ones the server writes (grad_parameters).

const SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

let table: Uint32Array | null = null;
function crc32(bytes: Uint8Array): number {
	if (!table) {
		table = new Uint32Array(256);
		for (let n = 0; n < 256; n++) {
			let c = n;
			for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
			table[n] = c >>> 0;
		}
	}
	let c = 0xffffffff;
	for (const b of bytes) c = table[(c ^ b) & 0xff] ^ (c >>> 8);
	return (c ^ 0xffffffff) >>> 0;
}

export const isPng = (bytes: Uint8Array) =>
	bytes.length > 8 && SIGNATURE.every((b, i) => bytes[i] === b);

function chunk(type: string, body: Uint8Array): Uint8Array {
	const out = new Uint8Array(12 + body.length);
	const view = new DataView(out.buffer);
	view.setUint32(0, body.length);
	const typed = new TextEncoder().encode(type);
	out.set(typed, 4);
	out.set(body, 8);
	const crcInput = new Uint8Array(4 + body.length);
	crcInput.set(typed, 0);
	crcInput.set(body, 4);
	view.setUint32(8 + body.length, crc32(crcInput));
	return out;
}

/** iTXt (UTF-8, uncompressed): keyword \0 flag method language \0 translated \0 text. */
function itxt(key: string, value: string): Uint8Array {
	const k = new TextEncoder().encode(key);
	const v = new TextEncoder().encode(value);
	const body = new Uint8Array(k.length + 5 + v.length);
	body.set(k, 0);
	body.set(v, k.length + 5); // the five bytes after the keyword stay 0
	return chunk('iTXt', body);
}

/** The PNG with these text chunks added before IEND (the bytes unchanged if it isn't a PNG). */
export function addPngTexts(png: Uint8Array, texts: Record<string, string>): Uint8Array {
	if (!isPng(png)) return png;
	const view = new DataView(png.buffer, png.byteOffset, png.byteLength);
	let pos = 8;
	let iend = -1;
	while (pos + 8 <= png.length) {
		const len = view.getUint32(pos);
		const type = String.fromCharCode(...png.subarray(pos + 4, pos + 8));
		if (type === 'IEND') {
			iend = pos;
			break;
		}
		pos += 12 + len;
	}
	if (iend < 0) return png;
	const extra = Object.entries(texts).map(([k, v]) => itxt(k, v));
	const size = png.length + extra.reduce((n, c) => n + c.length, 0);
	const out = new Uint8Array(size);
	out.set(png.subarray(0, iend), 0);
	let at = iend;
	for (const c of extra) {
		out.set(c, at);
		at += c.length;
	}
	out.set(png.subarray(iend), at);
	return out;
}

export function base64ToBytes(b64: string): Uint8Array {
	const bin = atob(b64.includes(',') ? b64.slice(b64.indexOf(',') + 1) : b64);
	const out = new Uint8Array(bin.length);
	for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
	return out;
}

export { crc32 };
