<script lang="ts">
  import { Check, Copy } from '@lucide/svelte'
  import { copyText } from '../clipboard'
  import { notify } from '../toast'
  import IconButton from './IconButton.svelte'

  // Puts `text` on the clipboard, and says so in place for a moment
  let {
    text,
    label,
    class: extra = '',
  }: { text: string; label: string; class?: string } = $props()

  let copied = $state(false)
  let timer: ReturnType<typeof setTimeout> | undefined
  $effect(() => () => clearTimeout(timer))

  async function copy() {
    if (!(await copyText(text))) {
      notify.error("Couldn't copy: select the text and copy it", 'copy')
      return
    }
    copied = true
    clearTimeout(timer)
    timer = setTimeout(() => (copied = false), 2000)
  }
</script>

<IconButton
  icon={copied ? Check : Copy}
  {label}
  title={copied ? 'Copied' : label}
  size="icon-xs"
  class={['text-muted-foreground', extra].join(' ')}
  onclick={(e: MouseEvent) => {
    e.stopPropagation()
    void copy()
  }}
/>
<span class="sr-only" role="status">{copied ? 'Copied' : ''}</span>
