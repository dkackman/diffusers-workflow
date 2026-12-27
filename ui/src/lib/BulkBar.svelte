<script lang="ts">
  // The bulk-action chrome a contact sheet with a selection needs: a sticky
  // bar while anything is ticked, and the select-all button above the grid.
  // Shared by the gallery and the assets page, which run the same selection
  // (see picks.svelte.ts) and had two copies of this markup and its CSS.
  import { Button, Tile } from 'carbon-components-svelte'
  import SplitScreen from 'carbon-icons-svelte/lib/SplitScreen.svelte'
  import Download from 'carbon-icons-svelte/lib/Download.svelte'
  import Star from 'carbon-icons-svelte/lib/Star.svelte'
  import TrashCan from 'carbon-icons-svelte/lib/TrashCan.svelte'
  import { COMPARE_MAX } from './compare'
  import type { Picks } from './picks.svelte'

  let {
    picks,
    visible,
    filterActive,
    busy = false,
    noun,
    allStarred = false,
    onstar,
    ondownload,
    ondelete,
    oncompare,
  }: {
    picks: Picks
    /** How many the grid is showing - what "select all" would take. */
    visible: number
    filterActive: boolean
    busy?: boolean
    /** What one row is, for the region label: 'file', 'asset'. */
    noun: string
    /** Every picked file is starred: the button then takes the star off. */
    allStarred?: boolean
    /** Only the gallery stars; without it no button shows. */
    onstar?: (next: boolean) => void
    ondownload: () => void
    ondelete: () => void
    /** Only the gallery compares; without it no button shows. */
    oncompare?: () => void
  } = $props()
</script>

{#if picks.size}
  <div class="picks" role="region" aria-label="selected {noun}s">
    <Tile noPadding>
      <strong>{picks.size} selected</strong>
      <span class="flex"></span>
      {#if oncompare}
        <Button
          kind="ghost"
          size="small"
          icon={SplitScreen}
          onclick={oncompare}
          disabled={busy || picks.size < 2 || picks.size > COMPARE_MAX}
          title={picks.size > COMPARE_MAX
            ? `compare up to ${COMPARE_MAX} at a time`
            : undefined}
          iconDescription="compare the selected {noun}s side by side"
        />
      {/if}
      {#if onstar}
        <Button
          kind="ghost"
          size="small"
          icon={Star}
          onclick={() => onstar(!allStarred)}
          disabled={busy}
          title="{allStarred ? 'unstar' : 'star'} the selected {noun}s"
        >
          {allStarred ? 'Unstar' : 'Star'}
        </Button>
      {/if}
      <Button
        kind="ghost"
        size="small"
        icon={Download}
        onclick={ondownload}
        disabled={busy}
        iconDescription="download the selected {noun}s as a .zip"
      />
      <Button
        kind="danger-ghost"
        size="small"
        icon={TrashCan}
        onclick={ondelete}
        disabled={busy}
        iconDescription="delete the selected {noun}s"
      />
      <Button
        kind="ghost"
        size="small"
        onclick={() => picks.clear()}
        disabled={busy}
        title="deselect everything"
      >
        Clear selection
      </Button>
    </Tile>
  </div>
{/if}

<Button
  kind="ghost"
  size="small"
  onclick={() => picks.selectAll()}
  disabled={visible === 0}
>
  Select all{filterActive ? ' matching' : ''} ({visible})
</Button>

<style>
  /* under Carbon's header, which is fixed */
  .picks {
    position: sticky;
    top: 3rem;
    z-index: 2;
  }
  .picks > :global(.bx--tile) {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    padding-left: var(--cds-spacing-05);
  }
</style>
