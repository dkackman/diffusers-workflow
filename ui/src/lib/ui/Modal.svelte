<script lang="ts">
  import type { Snippet } from 'svelte'
  import * as Dialog from '../kit/dialog'
  import { holdLayer, portalTarget } from './layers.svelte'

  let {
    open = $bindable(false),
    label,
    size = 'md',
    focus,
    onkeydowncapture,
    footer,
    children,
  }: {
    open?: boolean
    /** The dialog's name, shown as its heading */
    label: string
    /** `fill`, the whole window with no heading of its own, is for one file
     * shown large (MediaViewer; its look is `.viewer-sheet`, patterns.css) */
    size?: 'xs' | 'sm' | 'md' | 'lg' | 'fill'
    /** Where focus goes on open, as a selector, when not the first control.
     * A dialog that spends starts on Cancel */
    focus?: string
    /** Every key pressed inside the sheet, before its target sees it */
    onkeydowncapture?: (event: KeyboardEvent) => void
    /** The dialog's buttons, the main one last */
    footer?: Snippet
    children: Snippet
  } = $props()

  $effect(() => {
    if (open) return holdLayer()
  })
  const portal = portalTarget(() => open)
  let sheet = $state<HTMLElement | null>(null)

  const WIDTH = {
    xs: 'sm:max-w-sm',
    sm: 'sm:max-w-md',
    md: 'sm:max-w-xl',
    lg: 'sm:max-w-5xl',
    fill: 'viewer-sheet',
  }

  function start(event: Event) {
    const wanted = focus && sheet?.querySelector<HTMLElement>(focus)
    if (!wanted) return
    event.preventDefault()
    wanted.focus()
  }
  // A press on a toast (its Undo, its close) is not a press outside the
  // sheet: the sheet stays open under it
  function keepForToast(event: PointerEvent) {
    const target = event.target
    if (target instanceof Element && target.closest('[data-sonner-toaster]'))
      event.preventDefault()
  }
</script>

<!-- A modal: focus is trapped inside and returns to the trigger on close;
     Escape and an outside click close it -->
<Dialog.Root bind:open>
  <Dialog.Content
    bind:ref={sheet}
    portalProps={{ to: portal.to }}
    class={size === 'fill'
      ? WIDTH.fill
      : `flex max-h-[calc(100dvh-2rem)] flex-col ${WIDTH[size]}`}
    showCloseButton={size !== 'fill'}
    aria-label={size === 'fill' ? label : undefined}
    {onkeydowncapture}
    onOpenAutoFocus={start}
    onInteractOutside={keepForToast}
  >
    {#if size === 'fill'}
      {@render children()}
    {:else}
      <Dialog.Header class="pr-8">
        <Dialog.Title class="leading-snug wrap-anywhere">{label}</Dialog.Title>
      </Dialog.Header>
      <div class="-mx-4 min-h-0 flex-1 overflow-y-auto px-4 pb-1">
        {@render children()}
      </div>
      {#if footer}
        <Dialog.Footer class="py-3">{@render footer()}</Dialog.Footer>
      {/if}
    {/if}
  </Dialog.Content>
</Dialog.Root>
