<script lang="ts">
  import type { Snippet } from 'svelte'
  import * as Popover from '../kit/popover'
  import { holdLayer, portalTarget } from './layers.svelte'

  let {
    open = $bindable(false),
    label,
    align = 'start',
    trigger,
    children,
  }: {
    open?: boolean
    label: string
    align?: 'start' | 'center' | 'end'
    /** The button that opens it: the popover sits against it, and a press on
     * it is its own toggle's */
    trigger: Snippet
    children: Snippet
  } = $props()

  let anchor = $state<HTMLElement | null>(null)

  $effect(() => {
    if (open) return holdLayer()
  })
  // Closed from inside, focus goes back to the button that opened it; a press
  // elsewhere has already put it where it was meant to go
  function refocus(event: Event) {
    event.preventDefault()
    const at = document.activeElement
    const around = anchor?.closest('[role=dialog]')
    // the dialog it is in takes focus itself when what held it is gone
    const lost = !at || at === document.body || at === around
    if (lost || at.closest('[role=dialog]') !== around)
      anchor?.querySelector('button')?.focus()
  }
  const portal = portalTarget(() => open)
</script>

<!-- Non-modal: the page stays usable, so there is no aria-modal and no focus
     trap; focus moves in on open, and Escape or a press outside closes it. A
     popover holding controls is a non-modal dialog, a role Bits leaves to
     the caller -->
<span class="inline-flex" bind:this={anchor}>{@render trigger()}</span>
<Popover.Root bind:open>
  <Popover.Content
    portalProps={{ to: portal.to }}
    role="dialog"
    aria-label={label}
    customAnchor={anchor}
    side="bottom"
    {align}
    trapFocus={false}
    onCloseAutoFocus={refocus}
    class="w-80 max-w-[90vw] gap-3 p-3"
  >
    {@render children()}
  </Popover.Content>
</Popover.Root>
