// frontend/src/lib/stores/persist.test.ts
// Restoring runs here. Saving runs through $effect, which the unit project (Svelte's server
// build) doesn't run: the e2e check covers it in the browser.
import { writable, get } from 'svelte/store';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const server: { state: Record<string, unknown> } = { state: {} };
vi.mock('#lib/apiClient.js', () => ({
	get: vi.fn(async () => structuredClone(server.state)),
	put: vi.fn(async (_url: string, body: Record<string, unknown>) => {
		server.state = structuredClone(body);
		return { bytes: 1 };
	})
}));

describe('persisted UI state', () => {
	beforeEach(() => {
		vi.resetModules();
		server.state = { panel: { mode: 'maps', stale: 1 }, form: { prompt: 'saved' }, other: 5 };
	});

	it('restores saved parts into what is open, known fields only', async () => {
		const { persisted, persistStore, restoreState, persistence } =
			await import('./persist.svelte.js');
		const panel = persisted('panel', { mode: 'live', fit: true });
		const form = writable({ prompt: 'default', steps: 20 });
		persistStore('form', form);
		await restoreState();
		expect(persistence.restored).toBe(true);
		expect(panel).toEqual({ mode: 'maps', fit: true }); // 'stale' isn't a field: dropped
		expect(get(form)).toEqual({ prompt: 'saved', steps: 20 });
		// opened after the restore: gets its saved value at once
		const late = persisted('other-panel', { open: false });
		expect(late).toEqual({ open: false });
	});

	it('carries the newest value to a component mounted again', async () => {
		const { persisted, restoreState } = await import('./persist.svelte.js');
		await restoreState();
		const first = persisted('panel', { mode: 'live', fit: true });
		first.mode = 'compare';
		const again = persisted('panel', { mode: 'live', fit: true });
		expect(again.mode).toBe('compare');
	});

	it("stays read-only when the saved state couldn't be read", async () => {
		const api = await import('#lib/apiClient.js');
		vi.mocked(api.get).mockRejectedValueOnce(new Error('down'));
		const { persisted, restoreState, flush, persistence } = await import('./persist.svelte.js');
		persisted('panel', { mode: 'live', fit: true });
		await restoreState();
		await flush();
		expect(persistence.restored).toBe(false);
		expect(persistence.error).toBe('down');
		expect(vi.mocked(api.put)).not.toHaveBeenCalled();
	});
});
