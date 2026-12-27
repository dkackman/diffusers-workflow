<script lang="ts">
  import { tick, type Snippet } from 'svelte'
  import { Popover } from 'carbon-components-svelte'
  import { holdLayer } from './layers.svelte'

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

  let anchor: HTMLElement
  let content = $state<HTMLElement | null>(null)

  $effect(() => {
    if (open) return holdLayer()
  })
  // Non-modal: the page stays usable, so nothing is trapped. Focus moves in
  // on open, and back to the trigger when the popover closes over it
  $effect(() => {
    const inside = content
    if (!inside) return
    // its first control, or with none the panel itself
    void tick().then(() =>
      (
        inside.querySelector<HTMLElement>(
          'input, button, a[href], [tabindex="0"]',
        ) ?? inside
      ).focus({ preventScroll: true }),
    )
    return () => {
      const at = document.activeElement
      if (!at || at === document.body || inside.contains(at))
        anchor?.querySelector<HTMLElement>('button')?.focus()
    }
  })
  const ALIGN = {
    start: 'bottom-left',
    center: 'bottom',
    end: 'bottom-right',
  } as const
</script>

<span class="anchor" bind:this={anchor}>
  {@render trigger()}
  <Popover
    bind:open
    portalPopover
    closeOnOutsideClick
    closeOnEscape
    align={ALIGN[align]}
  >
    <div
      class="content"
      role="dialog"
      tabindex="-1"
      aria-label={label}
      bind:this={content}
    >
      {@render children()}
    </div>
  </Popover>
</span>

<style>
  .anchor {
    display: inline-flex;
  }
  .content {
    outline: none;
    min-width: min(20rem, 90vw);
    padding: var(--cds-spacing-05);
  }
</style>
