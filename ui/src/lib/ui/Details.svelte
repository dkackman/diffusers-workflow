<script lang="ts">
  // The engine's own text behind one line of plain words: the summary shows,
  // the detail opens on demand, and Copy puts all of it on the clipboard.
  // Detail given as lines keeps each line's tone: a 'warn' one reads as one
  import { CodeSnippet, Disclosure } from 'carbon-components-svelte'

  let {
    summary,
    detail,
    open = false,
  }: {
    summary: string
    detail: string | { text: string; tone: 'plain' | 'warn' }[]
    open?: boolean
  } = $props()

  const lines = $derived(
    typeof detail === 'string'
      ? [{ text: detail, tone: 'plain' as const }]
      : detail,
  )
  const text = $derived(lines.map((line) => line.text).join('\n'))
</script>

{#if text}
  <div class="details">
    <Disclosure {summary} {open} align="start">
      <!-- one source line: whitespace inside the snippet is shown -->
      <!-- prettier-ignore -->
      <CodeSnippet type="multi" wrapText fullWidth code={text} copyButtonDescription="copy {summary.toLowerCase()}">{#each lines as line, i (i)}{i ? '\n' : ''}<span class={{ warn: line.tone === 'warn' }}>{line.text}</span>{/each}</CodeSnippet>
    </Disclosure>
  </div>
{/if}

<style>
  /* A fold under one line of text, not a section of a page: a line tall */
  .details :global(.bx--disclosure__control) {
    min-height: var(--cds-spacing-07);
    padding-block: var(--cds-spacing-02);
  }
</style>
