<script lang="ts">
  import type { Snippet } from 'svelte'
  import { Button } from 'carbon-components-svelte'
  import ChevronDown from 'carbon-icons-svelte/lib/ChevronDown.svelte'
  import ChevronRight from 'carbon-icons-svelte/lib/ChevronRight.svelte'

  // The heading of a section that can be shut: a button that says whether
  // it is open. A folder name is a path segment the engine resolves, so it
  // is mono like every other name; a `library` is the heavier top level.
  let {
    label,
    count,
    collapsed,
    ontoggle,
    title,
    disabled = false,
    size = 'folder',
    children,
  }: {
    label: string
    count?: number
    collapsed: boolean
    ontoggle: () => void
    title?: string
    disabled?: boolean
    size?: 'folder' | 'library'
    children?: Snippet
  } = $props()
</script>

<Button
  kind="ghost"
  size={size === 'library' ? 'field' : 'small'}
  icon={collapsed ? ChevronRight : ChevronDown}
  class="groupheading"
  aria-expanded={!collapsed}
  onclick={ontoggle}
  {disabled}
  title={title ?? (collapsed ? 'expand this section' : 'collapse this section')}
>
  <span class={size}>{label}</span>
  {#if count != null}<span class="muted">&nbsp;({count})</span>{/if}
  {@render children?.()}
</Button>

<style>
  /* Carbon caps a button's width; a folder's path is as long as it is */
  :global(.bx--btn.groupheading) {
    justify-content: flex-start;
    min-width: 0;
    max-width: 100%;
    overflow-wrap: anywhere;
  }
  span {
    font-family: var(--cds-code-01-font-family);
  }
  .library {
    font-size: var(--cds-heading-03-font-size);
  }
</style>
