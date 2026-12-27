<script lang="ts">
  import { Checkbox } from 'carbon-components-svelte'
  // A tile's tick for the bulk actions, over its top corner. A sibling of
  // the tile rather than a child: a checkbox nested in a button is invalid,
  // and keeping them apart is what lets a plain click still open the file.
  // Its parent is the `.cellwrap` it is placed in
  import type { Picks } from './picks.svelte'

  let { picks, name, title }: { picks: Picks; name: string; title: string } =
    $props()
  const on = $derived(picks.has(name))

  // A click on Carbon's label arrives twice, once as the input's own: only
  // that one counts, and it carries the Shift that extends a range
  function pick(event: MouseEvent) {
    if (event.target instanceof HTMLInputElement)
      picks.toggle(name, event.shiftKey)
  }
</script>

<span class={['pickbox', { on }]}>
  <Checkbox
    hideLabel
    labelText="select {name}"
    checked={on}
    {title}
    onclick={pick}
  />
</span>

<style>
  /* Over the picture, so it brings its own ground to stay findable against
     a dark one; out of the way until the tile is hovered or it is wanted */
  .pickbox {
    position: absolute;
    top: var(--cds-spacing-02);
    left: var(--cds-spacing-02);
    z-index: 1;
    padding: 0 var(--cds-spacing-02);
    background: var(--cds-layer);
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
