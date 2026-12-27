<script lang="ts">
  import type { Snippet } from 'svelte'
  import type { HTMLButtonAttributes } from 'svelte/elements'

  // A press inside a sentence that goes somewhere on this page: a
  // link is an anchor, and a hash here is a route. It wraps with the line it
  // is in, which a Button does not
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
    color: var(--foreground);
    font: inherit;
    text-align: start;
    text-decoration: underline;
    cursor: pointer;
  }
  .textbutton:hover {
    color: var(--foreground);
  }
  .textbutton:focus-visible {
    outline: 1px solid var(--ring);
  }
</style>
