<script lang="ts">
  import { Button, Tile } from 'carbon-components-svelte'
  import type { WorkflowDefinition } from '../types'
  import CheckmarkOutline from 'carbon-icons-svelte/lib/CheckmarkOutline.svelte'
  import WarningAlt from 'carbon-icons-svelte/lib/WarningAlt.svelte'
  import Close from 'carbon-icons-svelte/lib/Close.svelte'
  import { describePlan } from '../plan'
  import { connection } from '../connection.svelte'
  import { placeFindings } from '../findings'
  import { findingPlace, type Place } from '../findingPlace'
  import { verdictOf } from '../runCheck.svelte'
  import type { ValidationResult } from '../types'
  import PlanLines from '../ui/PlanLines.svelte'
  import ErrorLine from '../ui/ErrorLine.svelte'

  // The verdict on the definition as it stands, and under it, whenever the
  // server sent a plan, what a run will do. The reader is the author, so
  // every warning stays visible: nothing is split off for one. An error
  // that names a step or variable `doc` still has offers to go to it
  // A check that failed outright has no answer: `error` says so instead
  let {
    validation,
    error = null,
    doc,
    ondismiss,
    onjump,
  }: {
    validation: ValidationResult | null
    error?: unknown
    doc: WorkflowDefinition
    ondismiss: () => void
    onjump: (place: Place) => void
  } = $props()

  const placed = $derived(
    validation
      ? placeFindings(validation, [])
      : { general: [], author: [], byVariable: {} },
  )
  const verdict = $derived(verdictOf(validation, error, placed))
  // A plan line that warns is the thing to read: its details open
  const planWarns = $derived(
    validation?.plan
      ? describePlan(
          validation.plan,
          connection.health?.workers.length || undefined,
        ).some((line) => line.tone === 'warn')
      : false,
  )
</script>

<Tile class="validation">
  <div class="head">
    {#if verdict}
      <div class="verdict {verdict.tone}">
        {#if verdict.tone === 'good'}<CheckmarkOutline />{/if}
        {verdict.text}
        {#if verdict.remedy}<span class="muted">{verdict.remedy}</span>{/if}
      </div>
    {/if}
    <span class="flex"></span>
    <Button
      kind="ghost"
      size="small"
      icon={Close}
      iconDescription="dismiss validation results"
      onclick={ondismiss}
    />
  </div>
  {#if error !== null && error !== undefined}<ErrorLine {error} />{/if}
  {#each placed.general as finding, i (i)}
    {const place = $derived(findingPlace(finding.path ?? null, doc))}
    <div class="error">
      {finding.text}
      {#if place}
        <Button kind="ghost" size="small" onclick={() => onjump(place)}>
          Go to {place.kind}
          {place.name}
        </Button>
      {/if}
    </div>
  {/each}
  {#each placed.author as finding, i (i)}
    <div class="warn"><WarningAlt /> {finding.text}</div>
  {/each}
  {#if validation?.plan}
    <!-- What a run of this definition, with these defaults, will do -
         the figure to expect before pressing Run, and the weights it
         would pull first, which the cost block never counts. Shown whenever
         the server sent one: a repo that isn't there makes the answer
         invalid but keeps its plan, under the error that names it -->
    <PlanLines plan={validation.plan} open={planWarns} />
  {/if}
</Tile>

<style>
  .head,
  .verdict,
  .warn {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-03);
  }
  /* A finding leads with an engine path that has no spaces to break at */
  .error,
  .warn {
    overflow-wrap: anywhere;
  }
</style>
