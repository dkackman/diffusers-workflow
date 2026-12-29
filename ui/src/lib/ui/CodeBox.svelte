<script lang="ts">
  import type { Snippet } from 'svelte'
  import CopyButton from './CopyButton.svelte'

  // Text for the engine or a terminal, with a button that copies all of it.
  // `children` draws it when its parts differ; `code` is what is copied
  let {
    code,
    copyLabel,
    wrap = false,
    children,
  }: {
    code: string
    copyLabel: string
    /** Long lines break rather than scroll */
    wrap?: boolean
    children?: Snippet
  } = $props()
</script>

<div class="bg-muted relative rounded-md text-xs">
  <!-- one source line: whitespace inside a <pre> is shown -->
  <!-- prettier-ignore -->
  <pre class={['max-h-80 overflow-auto py-2 pr-10 pl-3 leading-relaxed', wrap && 'whitespace-pre-wrap wrap-anywhere']}><code>{#if children}{@render children()}{:else}{code}{/if}</code></pre>
  <CopyButton text={code} label={copyLabel} class="absolute top-1 right-1" />
</div>
