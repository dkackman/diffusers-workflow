<script lang="ts">
  import Notice from '../ui/Notice.svelte'
  // A job's warnings: one about an argument the job was given stays in view,
  // the rest are for the workflow's author and fold away
  import { placeFindings } from '../findings'
  import Details from '../ui/Details.svelte'

  let { warnings, given }: { warnings: string[]; given: string[] } = $props()

  const placed = $derived(
    placeFindings({ valid: true, errors: [], warnings, error: null }, given),
  )
  // The job page has no field to sit under, so each says which argument it is about
  const warned = $derived(
    Object.entries(placed.byVariable).flatMap(([name, found]) =>
      found.map((f) => `${name}: ${f.text}`),
    ),
  )
</script>

{#each warned as text, i (i)}
  <Notice class="warnrow" kind="warning" title={text} />
{/each}
{#if placed.author.length}
  <Details
    summary="{placed.author.length} {placed.author.length === 1
      ? 'note'
      : 'notes'} for the workflow's author"
    detail={placed.author.map((f) => f.text).join('\n')}
  />
{/if}
