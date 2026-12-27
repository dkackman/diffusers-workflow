<script lang="ts">
  import type { Snippet } from 'svelte'
  import type { HTMLButtonAttributes } from 'svelte/elements'

  // A press inside a sentence that goes somewhere on this page: Carbon's
  // inline Link is an anchor, and a hash here is a route. It wraps with the
  // line it is in, which a Carbon Button does not
  let {
    children,
    class: name,
    ...rest
  }: { children: Snippet } & HTMLButtonAttributes = $props()
</script>

<!-- One line: whitespace inside would be underlined -->
<!-- prettier-ignore -->
<button type="button" {...rest} class={['textbutton', name]}>{@render children()}</button>

<style>
  .textbutton {
    display: inline;
    padding: 0;
    border: 0;
    background: none;
    color: var(--cds-link-primary);
    font: inherit;
    text-align: start;
    text-decoration: underline;
    cursor: pointer;
  }
  .textbutton:hover {
    color: var(--cds-link-primary-hover);
  }
  .textbutton:focus-visible {
    outline: 1px solid var(--cds-focus);
  }
</style>
