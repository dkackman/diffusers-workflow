<script lang="ts" generics="Id extends string">
  import { OverflowMenu, OverflowMenuItem } from 'carbon-components-svelte'
  import { holdLayer } from './layers.svelte'
  import type { MenuEntry } from './itemMenu'

  // The "more actions" button of a row, or of the request's header, and
  // the list it opens. What the list holds is the caller's (request/menuEntries.ts, WorkspaceTree)
  let {
    label,
    entries,
    onselect,
    size = 'sm',
  }: {
    /** Names the button and the list: "More actions for {title}" */
    label: string
    entries: MenuEntry<Id>[]
    /** An action entry was chosen, by its id */
    onselect: (id: Id) => void
    size?: 'xs' | 'sm' | 'md'
  } = $props()

  let open = $state(false)
  $effect(() => {
    if (open) return holdLayer()
  })
  // A rule is Carbon's divider on the entry after it
  const items = $derived(
    entries.flatMap((entry, i) =>
      entry.kind === 'rule'
        ? []
        : [{ entry, divider: entries[i - 1]?.kind === 'rule' }],
    ),
  )
</script>

<OverflowMenu bind:open {size} flipped portalMenu iconDescription={label}>
  {#each items as { entry, divider } (entry.label)}
    {#if entry.kind === 'link'}
      <OverflowMenuItem
        text={entry.label}
        href={entry.href}
        hasDivider={divider}
      />
    {:else}
      <OverflowMenuItem
        text={entry.label}
        disabled={entry.disabled}
        danger={entry.danger}
        hasDivider={divider}
        on:click={() => onselect(entry.id)}
      />
    {/if}
  {/each}
</OverflowMenu>
