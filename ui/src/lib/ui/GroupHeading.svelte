<script lang="ts">
  import type { Snippet } from 'svelte'
  import { Button } from '../kit/button'
  import ChevronDown from '@lucide/svelte/icons/chevron-down'
  import ChevronRight from '@lucide/svelte/icons/chevron-right'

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
  variant="ghost"
  size={size === 'library' ? 'default' : 'sm'}
  class="groupheading -ml-2 h-auto min-w-0 max-w-full shrink justify-start whitespace-normal wrap-anywhere aria-expanded:bg-transparent"
  aria-expanded={!collapsed}
  onclick={ontoggle}
  {disabled}
  title={title ?? (collapsed ? 'expand this section' : 'collapse this section')}
>
  {#if collapsed}<ChevronRight />{:else}<ChevronDown />{/if}
  <span class={size === 'library' ? 'library text-base' : 'text-sm'}>
    {label}
  </span>
  {#if count != null}<span class="muted">({count})</span>{/if}
  {@render children?.()}
</Button>
