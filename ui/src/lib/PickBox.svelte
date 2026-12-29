<script lang="ts">
  import CheckField from './ui/CheckField.svelte'
  // A tile's tick for the bulk actions, over its top corner. A sibling of
  // the tile rather than a child: a checkbox nested in a button is invalid,
  // and keeping them apart is what lets a plain click still open the file.
  // Its parent is the `.cellwrap` it is placed in
  import type { Picks } from './picks.svelte'

  let { picks, name, title }: { picks: Picks; name: string; title: string } =
    $props()
  const on = $derived(picks.has(name))
  // Held with Shift, a tick extends the last one to a range
  let shift = false
</script>

<span class={['pickbox', { on }]}>
  <CheckField
    hideLabel
    label="select {name}"
    bind:checked={() => on, () => picks.toggle(name, shift)}
    {title}
    onclickcapture={(event: MouseEvent) => (shift = event.shiftKey)}
  />
</span>

<style>
  /* Over the picture, so it brings its own ground to stay findable against
     a dark one; out of the way until the tile is hovered or it is wanted */
  .pickbox {
    position: absolute;
    top: var(--space-2);
    left: var(--space-2);
    z-index: 1;
    display: flex;
    border-radius: var(--radius-sm);
    background: var(--card);
    opacity: 0;
  }
  .pickbox.on,
  .pickbox:focus-within,
  :global(.cellwrap:hover) > .pickbox {
    opacity: 1;
  }
  /* Nothing hovers on a touch screen */
  @media (hover: none) {
    .pickbox {
      opacity: 1;
    }
  }
</style>
