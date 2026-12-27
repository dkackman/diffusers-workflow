<script lang="ts">
  import { Loading } from 'carbon-components-svelte'
  import Checkmark from 'carbon-icons-svelte/lib/Checkmark.svelte'
  import CircleDash from 'carbon-icons-svelte/lib/CircleDash.svelte'
  import TimeIcon from 'carbon-icons-svelte/lib/Time.svelte'
  import Locked from 'carbon-icons-svelte/lib/Locked.svelte'
  import Close from 'carbon-icons-svelte/lib/Close.svelte'
  import { ledgerMedia } from '../media'
  import type { LedgerOutput } from '../types'
  import OutputTile from '../ui/OutputTile.svelte'

  // What stands for a job in a request: its file as a tile, or - while
  // there is none - a same-size dashed slot whose icon says why. The slot is
  // not a tile: the tile is only ever the file
  let {
    output,
    state: shown,
    workspace,
    href = null,
    onopen,
    alt,
    size = 'row',
    picked = false,
  }: {
    /** The job's `output` as the ledger gives it; null when it wrote none */
    output: LedgerOutput | null
    /** The item's display state or the attempt's status: picks the slot's icon */
    state: string
    workspace: string
    /** The job it leads to; a proof inside a link passes none */
    href?: string | null
    /** Makes the tile a button that opens the file large, in place of the
     * link to the job; a slot still links */
    onopen?: () => void
    alt: string
    size?: 'row' | 'take' | 'cover'
    /** The take the user accepted: the tile's picked edge */
    picked?: boolean
  } = $props()

  const ICONS = {
    waiting: Locked,
    queued: TimeIcon,
    failed: Close,
    cancelled: Close,
    done: Checkmark,
    succeeded: Checkmark,
  }
  const TILE_SIZES = { row: 'strip', take: 'take', cover: 'mini' } as const
  const Icon = $derived(ICONS[shown as keyof typeof ICONS] ?? CircleDash)
  // A result that arrives while the page is open fades in; the one a row
  // is first drawn with does not
  // svelte-ignore state_referenced_locally
  const first = output?.name
  const arrived = $derived(!!output && output.name !== first)
</script>

{#if output}
  {#key output.name}
    <!-- Named where it stands alone; a proof inside a named link is not -->
    <span class={[`tilewrap as-${size ?? ''}`, { arrived }]}>
      <OutputTile
        file={ledgerMedia(output, workspace)}
        size={TILE_SIZES[size]}
        caption="none"
        href={onopen ? undefined : (href ?? undefined)}
        onclick={onopen}
        {alt}
        {picked}
        title={onopen
          ? 'open this file large'
          : href
            ? 'open the job'
            : undefined}
        aria-label={(onopen || href) && alt ? alt : undefined}
      />
    </span>
  {/key}
{:else if href}
  <a class="plain slot as-{size}" {href} title="open the job">
    {@render why()}
  </a>
{:else}
  <span class="slot as-{size}">{@render why()}</span>
{/if}

{#snippet why()}
  {#if shown === 'running'}
    <span class="running" aria-hidden="true">
      <Loading small withOverlay={false} description="" />
    </span>
  {:else}
    <Icon size={size === 'cover' ? 14 : 18} aria-hidden="true" />
  {/if}
{/snippet}

<style>
  /* The slot takes the frame of the tile it stands in for */
  .slot {
    flex: none;
    width: 96px;
    aspect-ratio: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 1px dashed var(--cds-border-subtle);
    color: var(--cds-text-secondary);
  }
  .slot.as-take {
    width: 240px;
    aspect-ratio: 4 / 3;
  }
  .slot.as-cover {
    width: 48px;
  }
  a.slot:hover {
    border-color: var(--cds-text-primary);
    color: var(--cds-text-primary);
  }
  .tilewrap {
    flex: none;
    display: flex;
  }
  .as-cover :global(.videobadge) {
    top: 2px;
    left: 2px;
    width: 14px;
    height: 14px;
  }
  .arrived :global(.tile-pic) {
    animation: proof-in 200ms ease-out;
  }
  @keyframes proof-in {
    from {
      opacity: 0;
    }
  }
  @media (prefers-reduced-motion: reduce) {
    .arrived :global(.tile-pic) {
      animation: none;
    }
  }
</style>
