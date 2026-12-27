<script lang="ts">
  // The bulk-action chrome a contact sheet with a selection needs: a sticky
  // bar while anything is ticked, and the select-all button above the grid.
  // Shared by the gallery and the assets page, which run the same selection
  // (see picks.svelte.ts) and had two copies of this markup and its CSS.
  import { Button } from './kit/button'
  import Box from './ui/Box.svelte'
  import IconButton from './ui/IconButton.svelte'
  import Columns2 from '@lucide/svelte/icons/columns-2'
  import Download from '@lucide/svelte/icons/download'
  import Star from '@lucide/svelte/icons/star'
  import Trash2 from '@lucide/svelte/icons/trash-2'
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
    <Box flush class="shadow-md">
      <strong class="font-medium">{picks.size} selected</strong>
      <span class="flex-1"></span>
      {#if oncompare}
        <IconButton
          icon={Columns2}
          onclick={oncompare}
          disabled={busy || picks.size < 2 || picks.size > COMPARE_MAX}
          title={picks.size > COMPARE_MAX
            ? `compare up to ${COMPARE_MAX} at a time`
            : undefined}
          label="compare the selected {noun}s side by side"
        />
      {/if}
      {#if onstar}
        <Button
          variant="ghost"
          size="sm"
          onclick={() => onstar(!allStarred)}
          disabled={busy}
          title="{allStarred ? 'unstar' : 'star'} the selected {noun}s"
        >
          <Star fill={allStarred ? 'currentColor' : 'none'} />
          {allStarred ? 'Unstar' : 'Star'}
        </Button>
      {/if}
      <IconButton
        icon={Download}
        onclick={ondownload}
        disabled={busy}
        label="download the selected {noun}s as a .zip"
      />
      <IconButton
        variant="destructive-ghost"
        icon={Trash2}
        onclick={ondelete}
        disabled={busy}
        label="delete the selected {noun}s"
      />
      <Button
        variant="ghost"
        size="sm"
        onclick={() => picks.clear()}
        disabled={busy}
        title="deselect everything"
      >
        Clear selection
      </Button>
    </Box>
  </div>
{/if}

<Button
  variant="ghost"
  size="sm"
  onclick={() => picks.selectAll()}
  disabled={visible === 0}
>
  Select all{filterActive ? ' matching' : ''} ({visible})
</Button>

<style>
  .picks {
    position: sticky;
    top: var(--space-2);
    z-index: 2;
  }
  .picks > :global([data-slot='box']) {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-1);
    padding: var(--space-1) var(--space-1) var(--space-1) var(--space-3);
  }
</style>
