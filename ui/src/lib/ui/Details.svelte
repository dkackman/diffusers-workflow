<script lang="ts">
  // The engine's own text behind one line of plain words: the summary shows,
  // the detail opens on demand, and Copy puts all of it on the clipboard.
  // Detail given as lines keeps each line's tone: a 'warn' one reads as one
  import CodeBox from './CodeBox.svelte'
  import Fold from './Fold.svelte'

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
  <Fold {summary} {open}>
    <!-- one source line: whitespace inside the snippet is shown -->
    <!-- prettier-ignore -->
    <CodeBox wrap code={text} copyLabel="copy {summary.toLowerCase()}">{#each lines as line, i (i)}{i ? '\n' : ''}<span class={{ warn: line.tone === 'warn' }}>{line.text}</span>{/each}</CodeBox>
  </Fold>
{/if}
