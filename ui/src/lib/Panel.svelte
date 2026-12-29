<script lang="ts">
  // A page's section: a box under its own h2, which names the
  // region. `href` makes the heading the way to the page the section is a
  // glance at; `aside` sits right after it, `actions` at the row's far end
  import type { Snippet } from 'svelte'
  import Box from './ui/Box.svelte'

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

<Box role="region" aria-labelledby={id} class={extra}>
  <div class="head">
    <h2 {id}>
      {#if href}<a {href}>{title}</a>{:else}{title}{/if}
    </h2>
    {@render aside?.()}
    {#if actions}<span class="flex-1"></span>{@render actions()}{/if}
  </div>
  {@render children()}
</Box>

<style>
  .head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
    min-height: var(--space-6);
    margin-bottom: var(--space-2);
  }
  .head a {
    color: var(--foreground);
  }
  .head a:hover {
    text-decoration: underline;
  }
</style>
