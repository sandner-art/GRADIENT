// frontend/src/lib/lab/panorama.ts
// Panoramas from pans: each view is placed where the camera was, later views on top.
// World coordinates: the first view's top-left is (0, 0); the panorama covers
// [ox, ox + width) × [oy, oy + height) and the current view sits at (fx, fy).

export interface Panorama {
	/** PNG data URL of the panorama so far (null: nothing placed yet) */
	image: string | null;
	ox: number;
	oy: number;
	width: number;
	height: number;
	/** where the current view goes */
	fx: number;
	fy: number;
	/** views placed */
	views: number;
}

export const emptyPanorama = (): Panorama => ({
	image: null,
	ox: 0,
	oy: 0,
	width: 0,
	height: 0,
	fx: 0,
	fy: 0,
	views: 0
});

/** The bounds after placing a w×h view at (fx, fy). */
export function placedBounds(p: Panorama, w: number, h: number) {
	if (!p.image) return { ox: p.fx, oy: p.fy, width: w, height: h };
	const ox = Math.min(p.ox, p.fx);
	const oy = Math.min(p.oy, p.fy);
	const right = Math.max(p.ox + p.width, p.fx + w);
	const bottom = Math.max(p.oy + p.height, p.fy + h);
	return { ox, oy, width: right - ox, height: bottom - oy };
}

function load(src: string): Promise<HTMLImageElement> {
	return new Promise((resolve, reject) => {
		const img = new Image();
		img.onload = () => resolve(img);
		img.onerror = () => reject(new Error("The panorama's image couldn't be read"));
		img.src = src;
	});
}

/** Place the current view (base64 PNG or data URL) into the panorama. */
export async function placeView(p: Panorama, view: string): Promise<Panorama> {
	const src = view.startsWith('data:') ? view : `data:image/png;base64,${view}`;
	const img = await load(src);
	const b = placedBounds(p, img.naturalWidth, img.naturalHeight);
	const canvas = document.createElement('canvas');
	canvas.width = b.width;
	canvas.height = b.height;
	const ctx = canvas.getContext('2d');
	if (!ctx) throw new Error('No canvas for the panorama');
	if (p.image) ctx.drawImage(await load(p.image), p.ox - b.ox, p.oy - b.oy);
	ctx.drawImage(img, p.fx - b.ox, p.fy - b.oy);
	return { ...p, ...b, image: canvas.toDataURL('image/png'), views: p.views + 1 };
}
