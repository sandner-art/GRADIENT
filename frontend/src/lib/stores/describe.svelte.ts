// frontend/src/lib/stores/describe.svelte.ts
// Which vision model "Describe" uses and what it writes; shared by every Describe button
// and kept across sessions (registered in session.svelte.ts).

export type DescribeBackend = 'ollama' | 'openai' | 'local';
export type DescribeStyle = 'prompt' | 'tags' | 'detailed';

export const describeSettings = $state<{
	backend: DescribeBackend | null;
	model: string | null;
	style: DescribeStyle;
}>({ backend: null, model: null, style: 'prompt' });
