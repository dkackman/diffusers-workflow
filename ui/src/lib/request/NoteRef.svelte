<script lang="ts">
  import { Badge, badgeVariants } from '../kit/badge'
  import { outputUrl } from '../apiUrls'
  import { wsHref } from '../routes'
  import type { LedgerNoteRef, LedgerRequest } from '../types'
  import { refLabel } from './noteRefs'

  // One thing a note for the agent is about, as a chip: a take's file
  // (linked to the file), a take (linked to its job), or an item (its
  // row). A reference that no longer holds is kept as written, greyed
  let {
    ref,
    request,
    workspace,
    ongo,
  }: {
    ref: LedgerNoteRef
    request: LedgerRequest
    workspace: string
    /** Go to an item's row, where the page has it; else the item's chip
     * links to the request page */
    ongo?: (key: string) => void
  } = $props()

  const label = $derived(refLabel(ref, request))
  const href = $derived(
    ref.output && ref.job
      ? outputUrl(ref.output, ref.job, workspace)
      : ref.job
        ? wsHref(workspace, 'jobs', ref.job)
        : wsHref(workspace, 'requests', request.id),
  )
</script>

<div title={ref.gone ? 'no longer exists' : undefined} class="ref">
  {#if ref.gone}
    <Badge variant="secondary" class="text-muted-foreground max-w-[24ch]">
      <s>{label}</s>
    </Badge>
  {:else if !ref.job && ongo}
    <button
      type="button"
      class="{badgeVariants({
        variant: 'secondary',
      })} hover:bg-accent max-w-[24ch]"
      onclick={() => ongo(ref.item)}
    >
      <span class="truncate">{label}</span>
    </button>
  {:else}
    <Badge
      variant="secondary"
      class="max-w-[24ch]"
      {href}
      target={ref.output ? '_blank' : undefined}
    >
      <span class="truncate">{label}</span>
    </Badge>
  {/if}
</div>

<style>
  .ref {
    display: inline-flex;
  }
</style>
