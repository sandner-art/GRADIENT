// frontend/src/lib/stores/session.svelte.ts
// What GRADIENT keeps of a working session across reloads and restarts (see persist):
// the open tab and gallery view, both render forms, the Lab's settings and tool, and the
// Explorer's place (session, path, region, step, zooms, panorama). Components keep their
// own sub-tabs and settings with persisted().

import { explore } from '#lib/lab/explore.svelte.js';
import { describeSettings } from './describe.svelte.js';
import { lab } from '#lib/lab/labState.svelte.js';
import { i2iFormStore } from './i2iFormStore.js';
import { tabFromHash } from './nav.svelte.js';
import { persistPart, persistStore, restoreState } from './persist.svelte.js';
import { t2iFormStore } from './t2iFormStore.js';
import { ui, type GalleryView, type Tab } from './ui.svelte.js';

/** a tab in the address (#lab) wins over the saved one */
const startedWithTab = typeof location !== 'undefined' && !!tabFromHash(location.hash);

type Saved<T> = Partial<T> | null | undefined;

export function keepSession(): Promise<void> {
	persistPart(
		'ui',
		() => ({ tab: ui.tab, galleryView: ui.galleryView, galleryFilter: ui.galleryFilter }),
		(value) => {
			const v = value as Saved<{
				tab: Tab;
				galleryView: GalleryView;
				galleryFilter: typeof ui.galleryFilter;
			}>;
			if (!v) return;
			if (v.tab && !startedWithTab && tabFromHash(v.tab)) ui.tab = v.tab;
			if (v.galleryView) ui.galleryView = v.galleryView;
			if (v.galleryFilter) ui.galleryFilter = v.galleryFilter;
		}
	);
	persistStore('t2i', t2iFormStore);
	persistStore('i2i', i2iFormStore);
	persistPart(
		'lab',
		() => ({ base: lab.base, tool: lab.tool, lanes: lab.lanes }),
		(value) => {
			const v = value as Saved<typeof lab>;
			if (!v) return;
			if (v.base) lab.base = { ...lab.base, ...v.base };
			if (v.tool) lab.tool = v.tool;
			if (Array.isArray(v.lanes)) lab.lanes = v.lanes;
		}
	);
	persistPart(
		'explore',
		() =>
			explore.session
				? {
						session: explore.session,
						mask: explore.mask,
						step: explore.step,
						zooms: explore.zooms,
						panorama: explore.panorama
					}
				: null,
		(value) => {
			const v = value as Saved<{
				session: typeof explore.session;
				mask: string | null;
				step: number;
				zooms: typeof explore.zooms;
				panorama: typeof explore.panorama;
			}>;
			if (!v?.session || explore.session) return; // never replace work already open
			explore.session = v.session;
			explore.start = null; // shown again on demand (Resume): a render costs time
			explore.mask = v.mask ?? null;
			explore.step = v.step ?? 0;
			explore.zooms = v.zooms ?? [];
			explore.panorama = v.panorama ?? null;
		}
	);
	persistPart(
		'describe',
		() => describeSettings,
		(value) => {
			const v = value as Saved<typeof describeSettings>;
			if (!v) return;
			if (v.backend !== undefined) describeSettings.backend = v.backend;
			if (v.model !== undefined) describeSettings.model = v.model;
			if (v.style) describeSettings.style = v.style;
		}
	);
	return restoreState();
}
