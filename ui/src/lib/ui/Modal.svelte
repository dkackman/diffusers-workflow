<script lang="ts">
  import { tick, type Snippet } from 'svelte'
  import {
    ComposedModal,
    ModalBody,
    ModalFooter,
    ModalHeader,
    Portal,
  } from 'carbon-components-svelte'
  import { holdLayer, portalTarget } from './layers.svelte'

  let {
    open = $bindable(false),
    label,
    size,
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
    size?: 'xs' | 'sm' | 'lg' | 'fill'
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

  // Carbon gives focus back as the sheet closes; one unmounted while open (a
  // viewer whose file went) never closes, so its opener gets it here
  $effect(() => {
    if (!open) return
    const opener = document.activeElement
    return () =>
      void tick().then(() => {
        const at = document.activeElement
        if ((!at || at === document.body) && opener instanceof HTMLElement)
          opener.focus()
      })
  })

  // What is inside mounts afresh on each opening, and stays until Carbon has
  // slid the sheet away and given focus back
  let mounted = $state(false)
  $effect.pre(() => {
    if (open) mounted = true
  })
</script>

{#if mounted}
  <Portal target={portal.to}>
    <ComposedModal
      bind:open
      size={size === 'fill' ? undefined : size}
      containerClass={size === 'fill' ? 'viewer-sheet' : ''}
      aria-label={size === 'fill' ? label : undefined}
      preventCloseOnClickOutside={false}
      selectorPrimaryFocus={focus}
      {onkeydowncapture}
      on:transitionend={({ detail }) => {
        if (!detail.open) mounted = false
      }}
    >
      {#if size === 'fill'}
        {@render children()}
      {:else}
        <ModalHeader title={label} />
        <ModalBody hasForm>{@render children()}</ModalBody>
        {#if footer}<ModalFooter>{@render footer()}</ModalFooter>{/if}
      {/if}
    </ComposedModal>
  </Portal>
{/if}
