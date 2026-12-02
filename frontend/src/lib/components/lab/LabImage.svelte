<!-- frontend/src/lib/components/lab/LabImage.svelte -->
<!-- A Lab image with a download button (named after what it shows). The PNG already carries
     its settings and what the map means; dropping it on GRADIENT reads them back. -->
<script lang="ts">
	import { downloadBase64, extOf, labFileName, type LabFileParts } from '#lib/labFiles.js';
	import * as ui from '#lib/lab/ui.js';

	interface Props {
		/** the image as base64 (PNG or WEBP) */
		b64: string;
		alt: string;
		/** what the file name says (tool, map, item, seed, cfg, model) */
		file: Omit<LabFileParts, 'ext'>;
		/** classes of the image */
		class?: string;
		/** classes of the wrapper (block by default) */
		wrap?: string;
	}
	let { b64, alt, file, class: cls = '', wrap = 'block' }: Props = $props();

	const name = $derived(labFileName({ ...file, ext: extOf(b64) }));
</script>

<span class="group relative {wrap}">
	<img src={ui.img(b64)} {alt} class={cls} />
	<button
		type="button"
		class="absolute top-1 right-1 rounded bg-white/85 px-1.5 py-0.5 text-xs text-gray-800 opacity-0 shadow ring-1 ring-gray-300 transition group-hover:opacity-100 focus:opacity-100 dark:bg-gray-900/85 dark:text-gray-100 dark:ring-gray-600"
		title="Download {name}"
		aria-label="Download {name}"
		onclick={(e) => {
			e.stopPropagation();
			downloadBase64(b64, name);
		}}>↓ Save</button
	>
</span>
