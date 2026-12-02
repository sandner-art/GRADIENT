<!-- frontend/src/lib/components/shared/HfToken.svelte -->
<!-- The Hugging Face token: where it comes from and whose it is; paste one for this session or
     save it (as `hf auth login`); check access to a gated repo before downloading. -->
<script lang="ts">
	import { get, post } from '#lib/apiClient.js';
	import { apiErrorMessage } from '#lib/utils/format.js';

	interface Props {
		/** the token pasted for this session (sent with downloads) */
		token: string;
		/** a gated repo to check, e.g. the one whose download failed */
		repo?: string | null;
		onsaved?: () => void;
	}
	let { token = $bindable(), repo = null, onsaved }: Props = $props();

	interface Info {
		configured: boolean;
		source: string | null;
		user: string | null;
		role?: string | null;
		error?: string | null;
	}
	interface Access {
		ok: boolean;
		user: string | null;
		reason: string | null;
		message: string;
	}
	let info = $state<Info | null>(null);
	let access = $state<Access | null>(null);
	let note = $state<string | null>(null);
	let checkRepo = $state('');
	let busy = $state(false);

	async function load() {
		try {
			info = await get<Info>('/models/hf-token');
		} catch {
			info = null;
		}
	}
	$effect(() => {
		void load();
	});
	$effect(() => {
		if (repo) checkRepo = repo;
	});

	async function check() {
		if (!checkRepo.trim()) return;
		busy = true;
		try {
			access = await post<Access>('/models/hf-token/check', {
				repo_id: checkRepo.trim(),
				token: token.trim() || null
			});
		} catch (e) {
			access = { ok: false, user: null, reason: 'error', message: apiErrorMessage(e) };
		} finally {
			busy = false;
		}
	}
	async function save() {
		busy = true;
		try {
			const r = await post<{ user: string; note: string | null }>('/models/hf-token', {
				token: token.trim()
			});
			note = r.note ?? `Saved: the token of ${r.user} is used from now on.`;
			token = '';
			await load();
			onsaved?.();
		} catch (e) {
			note = apiErrorMessage(e);
		} finally {
			busy = false;
		}
	}
	const ROLE: Record<string, string> = {
		read: 'read',
		write: 'write',
		fineGrained: 'fine-grained'
	};
</script>

<div class="space-y-2 text-sm">
	<p class="text-gray-600 dark:text-gray-300">
		Gated models (marked 🔒) need their licence accepted on Hugging Face and a token of the same
		account.
		{#if info?.configured}
			{#if info.user}
				<span class="font-medium text-emerald-700 dark:text-emerald-400"
					>Token of <b>{info.user}</b>{info.role ? ` (${ROLE[info.role] ?? info.role})` : ''}</span
				>, from {info.source}.
			{:else}
				<span class="font-medium text-amber-700 dark:text-amber-400"
					>A token from {info.source} is set{info.error ? `, but ${info.error}` : ''}.</span
				>
			{/if}
		{:else if info}
			No token yet.
		{/if}
	</p>
	<div class="flex flex-wrap items-center gap-2">
		<input
			type="password"
			autocomplete="off"
			placeholder={info?.configured ? 'hf_… (use another for this session)' : 'hf_…'}
			bind:value={token}
			aria-label="Hugging Face token"
			class="w-64 rounded-md border border-gray-300 px-2 py-1 text-sm dark:border-gray-600 dark:bg-gray-700"
		/>
		<button
			type="button"
			class="rounded border border-gray-300 px-2 py-1 text-xs hover:bg-gray-50 disabled:opacity-50 dark:border-gray-600 dark:hover:bg-gray-700"
			disabled={busy || !token.trim()}
			title="Store it as `hf auth login` does: used from now on, also after a restart"
			onclick={save}>Save token</button
		>
		<input
			class="w-72 rounded-md border border-gray-300 px-2 py-1 text-xs dark:border-gray-600 dark:bg-gray-700"
			placeholder="black-forest-labs/flux-3-image-klein"
			aria-label="Repository to check"
			bind:value={checkRepo}
		/>
		<button
			type="button"
			class="rounded border border-gray-300 px-2 py-1 text-xs hover:bg-gray-50 disabled:opacity-50 dark:border-gray-600 dark:hover:bg-gray-700"
			disabled={busy || !checkRepo.trim()}
			onclick={check}>Check access</button
		>
	</div>
	{#if access}
		<p
			class="text-xs {access.ok
				? 'text-emerald-700 dark:text-emerald-400'
				: 'text-red-700 dark:text-red-300'}"
			role="status"
		>
			{access.message}
		</p>
	{/if}
	{#if note}<p class="text-xs text-gray-600 dark:text-gray-400" role="status">{note}</p>{/if}
	<p class="text-xs text-gray-500">
		A pasted token is used for this session's downloads; <i>Save token</i> keeps it. Create one at
		<a
			class="text-indigo-600 underline dark:text-indigo-400"
			href="https://huggingface.co/settings/tokens"
			target="_blank"
			rel="noreferrer">huggingface.co/settings/tokens</a
		>: a <i>Read</i> token, or a fine-grained one with
		<i>Read access to contents of all public gated repos you can access</i>.
	</p>
</div>
