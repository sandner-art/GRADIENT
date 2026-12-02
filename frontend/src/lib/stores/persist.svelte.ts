// frontend/src/lib/stores/persist.svelte.ts
// Session state that survives tab switches, reloads and restarts. Named parts (the open
// tab, the render forms, the Lab, the Explorer's place, the Maps pane's lights...) are saved
// to the workspace (PUT /ui/state) a moment after they change and restored when the app
// starts (GET /ui/state). Module state registers with persistPart(); component state uses
// persisted(), which returns a reactive object already holding the saved value.

import { get as apiGet, put as apiPut } from '#lib/apiClient.js';
import { get as storeValue, type Writable } from 'svelte/store';

interface Part {
	read: () => unknown;
	write: (value: unknown) => void;
	stop: () => void;
}

const SAVE_DELAY = 1200; // ms after the last change
// plain (not reactive) on purpose: the parts' own state is what effects watch
// eslint-disable-next-line svelte/prefer-svelte-reactivity
const parts = new Map<string, Part>();
// eslint-disable-next-line svelte/prefer-svelte-reactivity
const dirty = new Set<string>();
let saved: Record<string, unknown> = {};
let loaded = false; // nothing is saved before the saved state is read (it would be lost)
let timer: ReturnType<typeof setTimeout> | null = null;

/** whether the saving works (false after a failed save, e.g. the API is down) */
export const persistence = $state({ restored: false, error: null as string | null });

function schedule() {
	if (!loaded) return;
	if (timer) clearTimeout(timer);
	timer = setTimeout(() => void flush(), SAVE_DELAY);
}

/** Save the changed parts now (also used when the page is hidden). */
export async function flush() {
	if (timer) clearTimeout(timer);
	timer = null;
	if (!loaded || !dirty.size) return;
	const body: Record<string, unknown> = { ...saved };
	for (const key of dirty) {
		const part = parts.get(key);
		if (part) body[key] = $state.snapshot(part.read());
	}
	dirty.clear();
	saved = body;
	try {
		await apiPut('/ui/state', body);
		persistence.error = null;
	} catch (e) {
		persistence.error = e instanceof Error ? e.message : String(e);
	}
}

/**
 * Keep a part of the UI state across restarts: `read` returns it (reactive state, read
 * deeply), `write` puts a saved value back. Registering again under the same key (a
 * component mounted again) carries the newest value over.
 */
export function persistPart(key: string, read: () => unknown, write: (value: unknown) => void) {
	const previous = parts.get(key);
	const carried = previous ? $state.snapshot(previous.read()) : undefined;
	previous?.stop();
	if (previous) write(carried);
	else if (loaded && key in saved) write(saved[key]);
	const stop = $effect.root(() => {
		$effect(() => {
			$state.snapshot(read()); // tracks every field
			dirty.add(key); // (the first run too: effects may first run after a change)
			schedule();
		});
	});
	parts.set(key, { read, write, stop });
}

/** A writable store kept across restarts (its saved fields over the current ones). */
export function persistStore<T extends object>(key: string, store: Writable<T>) {
	const mirror = $state({ value: storeValue(store) });
	store.subscribe((v) => {
		mirror.value = v;
	});
	persistPart(
		key,
		() => mirror.value,
		(v) => {
			if (v && typeof v === 'object') store.update((cur) => ({ ...cur, ...(v as Partial<T>) }));
		}
	);
}

/** Copy the saved fields that `target` knows (so an old saved shape can't add junk). */
export function assignKnown(target: Record<string, unknown>, value: unknown) {
	if (!value || typeof value !== 'object') return;
	for (const [k, v] of Object.entries(value as Record<string, unknown>))
		if (k in target && v !== undefined) target[k] = v;
}

/**
 * Component state kept across restarts and remounts: a reactive object starting as
 * `initial`, with the saved fields on top.
 */
export function persisted<T extends Record<string, unknown>>(key: string, initial: T): T {
	const state = $state(structuredClone(initial)) as T;
	persistPart(
		key,
		() => state,
		(v) => assignKnown(state, v)
	);
	return state;
}

/** Read the saved state and put it back into every registered part (once, at start). */
export async function restoreState(): Promise<void> {
	try {
		const data = await apiGet<Record<string, unknown>>('/ui/state');
		saved = data && typeof data === 'object' ? data : {};
	} catch (e) {
		persistence.error = e instanceof Error ? e.message : String(e);
		return; // without the saved state, saving would overwrite it: stay read-only
	}
	for (const [key, part] of parts) if (key in saved) part.write(saved[key]);
	loaded = true;
	persistence.restored = true;
	if (typeof document !== 'undefined')
		document.addEventListener('visibilitychange', () => {
			if (document.visibilityState === 'hidden') void flush();
		});
}

/** Forget the saved state (a fresh start next time). */
export async function forgetState() {
	saved = {};
	dirty.clear();
	await apiPut('/ui/state', {});
}
