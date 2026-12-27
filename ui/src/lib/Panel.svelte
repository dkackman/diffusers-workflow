<script lang="ts">
  // A page's section: a Carbon Tile under its own h2, which names the
  // region. `href` makes the heading the way to the page the section is a
  // glance at; `aside` sits right after it, `actions` at the row's far end
  import type { Snippet } from 'svelte'
  import { Tile } from 'carbon-components-svelte'

  let {
    title,
    href,
    aside,
    actions,
    class: extra = '',
    children,
  }: {
    title: string
    href?: string
    aside?: Snippet
    actions?: Snippet
    class?: string
    children: Snippet
  } = $props()
  const id = $props.id()
</script>

<Tile role="region" aria-labelledby={id} class={extra}>
  <div class="head">
    <h2 {id}>
      {#if href}<a {href}>{title}</a>{:else}{title}{/if}
    </h2>
    {@render aside?.()}
    {#if actions}<span class="flex"></span>{@render actions()}{/if}
  </div>
  {@render children()}
</Tile>

<style>
  .head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-03);
    min-height: var(--cds-spacing-07);
    margin-bottom: var(--cds-spacing-03);
  }
  .head a {
    color: var(--cds-link-primary);
  }
  .head a:hover {
    text-decoration: underline;
  }
</style>
