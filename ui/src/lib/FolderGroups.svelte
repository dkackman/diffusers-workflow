<script lang="ts">
  import { Button } from 'carbon-components-svelte'
  import type { Snippet } from 'svelte'
  import Add from 'carbon-icons-svelte/lib/Add.svelte'
  import { collapsedState, type Collapsed } from './collapsed.svelte'
  import GroupHeading from './ui/GroupHeading.svelte'
  import { groupNames, groupOf as defaultGroupOf } from './grouping'

  let {
    names,
    collapseKey = '',
    collapsed = undefined,
    filterActive,
    newHref = undefined,
    onnewingroup = undefined,
    minColumn = '210px',
    groupOf = defaultGroupOf,
    rank = undefined,
    heading = (group: string) => `${group}/`,
    card,
  }: {
    names: string[]
    /** Where the shut folders are remembered, unless the page holds them */
    collapseKey?: string
    /** The shut folders, held by a page whose own order leaves them out
     * (the gallery's picks and viewer) */
    collapsed?: Collapsed
    filterActive: boolean
    newHref?: string
    onnewingroup?: (group: string) => void
    minColumn?: string
    /** Which folder a name belongs to. The gallery passes its own: its
     * names carry a run id that the server has already folded into `folder`. */
    groupOf?: (name: string) => string
    /** Where a group sits, when its groups are not folders (the gallery's
     * dates); folders sort as `groupNames` sorts them */
    rank?: (group: string) => number
    /** How a group's heading reads: a folder ends in a slash */
    heading?: (group: string) => string
    card: Snippet<[string]>
  } = $props()

  // svelte-ignore state_referenced_locally
  const shut = collapsed ?? collapsedState(collapseKey)

  const grouped = $derived(groupNames(names, groupOf, rank))
  const groups = $derived([...grouped.keys()])
  const inGroup = (group: string) => grouped.get(group) ?? []
  // While filtering, everything stays visible - a collapsed folder hiding
  // matches would make the filter look broken
  const isOpen = (group: string) => filterActive || !shut.has(group)
  // ...so the toggle is off then, and says why
  const toggleTitle = (group: string) =>
    filterActive
      ? 'Showing every match while the filter is on'
      : `${isOpen(group) ? 'collapse' : 'expand'} this ${rank ? 'group' : 'folder'}`
</script>

{#each groups as group (group)}
  {#if group}
    <div class="grouprow">
      <GroupHeading
        label={heading(group)}
        count={inGroup(group).length}
        collapsed={!isOpen(group)}
        disabled={filterActive}
        ontoggle={() => shut.toggle(group)}
        title={toggleTitle(group)}
      />
      {#if newHref}
        <Button
          kind="ghost"
          size="small"
          icon={Add}
          iconDescription="new in {group}/"
          href={newHref}
          onclick={() => onnewingroup?.(group)}
        />
      {/if}
    </div>
  {/if}
  {#if isOpen(group)}
    <div
      class="grid"
      style="grid-template-columns: repeat(auto-fill, minmax({minColumn}, 1fr))"
    >
      {#each inGroup(group) as name (name)}
        {@render card(name)}
      {/each}
    </div>
  {/if}
{/each}

<style>
  .grouprow {
    display: flex;
    align-items: center;
    margin: var(--cds-spacing-05) 0 var(--cds-spacing-03);
  }

  /* Cards are deliberately not equal height - one that has produced
     something carries a picture and one that has not does not - so rows
     align to the top rather than stretching the short ones */
  .grid {
    display: grid;
    align-items: start;
    gap: var(--cds-spacing-04);
  }
</style>
