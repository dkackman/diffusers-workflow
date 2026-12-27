<script lang="ts">
  import {
    Button,
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow,
    Tag,
    Tile,
  } from 'carbon-components-svelte'
  import { fromAction } from 'svelte/attachments'
  import type { WorkflowDefinition } from '../types'
  /* A chained step's segments, one row each, read-only (#1475): the
   * segment's frame, how many renders its check tried, each measure its
   * kept attempt computed against the ceiling, and whether it was resumed or
   * repaired. One panel per chained step in the job's manifest; a job with
   * no chained step renders nothing. The rows are `chainRows`'s.
   *
   * Each row offers Repair this segment, and a take that stopped short of
   * its plan offers Continue the chain (#1476): when each is offered, and
   * what it sends, is `chainActions`'s. Repair opens the repair template's
   * workflow page with its fields filled; nothing runs until Run there.
   * Continue reruns this job, behind a confirm. */
  import { api, outputUrl } from '../api'
  import { describeError } from '../apiErrors'
  import {
    chainModel,
    continueAction,
    continueConfirmText,
    continueValidation,
    repairAction,
    repairTemplateModels,
    type ContinueAction,
  } from '../chainActions'
  import { WORKFLOW_PREFILL_KEY } from '../workflowPrefill'
  import { confirmDialog } from '../confirm.svelte'
  import { describeEstimate } from '../plan'
  import { go, goCarrying } from '../router.svelte'
  import { action } from '../action.svelte'
  import { resource } from '../resource.svelte'
  import {
    attemptsText,
    chainContext,
    chainRows,
    measureText,
    thumbSrc,
    type ChainRow,
    type ChainTable,
  } from '../chainRows'
  import type { JobDetail } from '../types'

  let {
    job,
    definition = null,
  }: { job: JobDetail; definition?: WorkflowDefinition | null } = $props()

  const tables = $derived(
    (job.manifest ?? [])
      .map((entry) =>
        chainRows(
          entry,
          chainContext(
            definition,
            entry.step,
            job.arguments as Record<string, unknown>,
          ),
        ),
      )
      .filter((table): table is ChainTable => table !== null),
  )

  // The models the repair template loads: read once there is a chain to
  // offer it on, and again when a workflow is saved. Unreadable, it repairs
  // nothing
  const hasChain = $derived(tables.length > 0)
  const modelsRead = resource(
    () => (hasChain ? repairTemplateModels() : Promise.resolve([])),
    { watch: ['workflows'] },
  )
  const models = $derived(modelsRead.data ?? [])

  const args = $derived(job.arguments as Record<string, unknown>)
  const repairFor = (table: ChainTable, row: ChainRow) =>
    repairAction(table, row, chainModel(definition, table.step, args), models)

  function repair(table: ChainTable, row: ChainRow) {
    const action = repairFor(table, row)
    if (!action.enabled) return
    goCarrying(
      ['ws', job.workspace, 'workflows', ...action.workflow.split('/')],
      {
        [WORKFLOW_PREFILL_KEY]: JSON.stringify({
          workflow: action.workflow,
          arguments: action.arguments,
        }),
      },
    )
  }

  let pricing = $state(false)
  // The estimate the confirm quotes: the validate route's plan for the
  // rerun's merged arguments, the figure line every plan shows. One that
  // cannot be priced says so rather than reading as free
  async function continueEstimate(action: ContinueAction): Promise<string> {
    const asked = continueValidation(
      { ...job, arguments: job.arguments as Record<string, unknown> },
      action,
      definition,
    )
    if (!asked) return describeEstimate(null).text
    try {
      const answer = await api.validate(asked)
      if (!answer.valid) return 'none - a job would be refused'
      return describeEstimate(answer.plan?.estimate ?? null).text
    } catch (e) {
      return `none - could not price it (${describeError(e).title})`
    }
  }

  const rerunChain = action(
    async (action: ContinueAction) => {
      const next = await api.rerunJob(job.id, { arguments: action.arguments })
      go('ws', job.workspace, 'jobs', next.id)
    },
    { doing: 'continue the chain' },
  )

  async function continueChain(table: ChainTable, action: ContinueAction) {
    pricing = true
    const estimate = await continueEstimate(action).finally(
      () => (pricing = false),
    )
    const ok = await confirmDialog(continueConfirmText(table, estimate), {
      confirmLabel: 'Continue',
    })
    if (ok) await rerunChain.run(action)
  }

  const fileUrl = (path: string) => outputUrl(path, job.id, job.workspace)

  const plannedText = (table: ChainTable) =>
    table.planned === null
      ? `${table.rows.length} segments`
      : `${table.rows.length} of ${table.planned} planned`

  // Not every row records every measure: a seam measure has no value on
  // segment 1. The table's columns are the measures any row records
  const columns = (table: ChainTable) => table.measureNames

  const anyChecked = (table: ChainTable) =>
    table.rows.some((row) => row.measureState !== 'unchecked')

  // Load a thumbnail only once it is near the viewport: a long chain is
  // dozens of videos. Without an observer (jsdom), load at once
  function lazy(node: HTMLVideoElement, src: string) {
    const load = () => {
      if (node.getAttribute('src') !== src) node.src = src
    }
    if (typeof IntersectionObserver === 'undefined') {
      load()
      return { update: (next: string) => ((src = next), load()) }
    }
    const observer = new IntersectionObserver(
      (seen) => {
        if (seen.some((e) => e.isIntersecting)) {
          load()
          observer.disconnect()
        }
      },
      { rootMargin: '200px' },
    )
    observer.observe(node)
    return {
      update(next: string) {
        src = next
        if (node.getAttribute('src')) load()
      },
      destroy: () => observer.disconnect(),
    }
  }

  // With no frame rate on record, seek by the segment's share of the take
  function seekByFraction(event: Event, row: ChainRow) {
    if (!row.thumb || row.thumb.seconds !== null) return
    const video = event.currentTarget as HTMLVideoElement
    if (Number.isFinite(video.duration) && video.duration > 0)
      video.currentTime = video.duration * row.thumb.fraction
  }

  const VERDICTS: Record<string, 'green' | 'magenta' | 'red'> = {
    pass: 'green',
    warn: 'magenta',
    fail: 'red',
  }

  const measureLabel = (row: ChainRow) =>
    row.measureState === 'resumed'
      ? 'not recorded - resumed from an earlier job'
      : row.measureState === 'not-recorded'
        ? 'not recorded'
        : 'nothing measured'
</script>

{#each tables as table (table.step)}
  {const more = $derived(continueAction(table, definition))}
  <Tile
    role="region"
    class="chain-segments"
    aria-label="Chain segments: {table.step}"
  >
    <h2>
      Segments <span class="step mono">{table.step}</span>
      <span class="planned">{plannedText(table)}</span>
    </h2>
    {#if more}
      <div class="continue">
        <Button
          kind="tertiary"
          size="small"
          disabled={rerunChain.busy || pricing}
          onclick={() => continueChain(table, more)}
          title="queue this job again, resuming from segment {table.rows
            .length} and rendering the rest of the plan"
        >
          {rerunChain.busy
            ? 'Queueing…'
            : pricing
              ? 'Pricing…'
              : 'Continue the chain'}
        </Button>
      </div>
    {/if}
    <Table size="short">
      <TableHead>
        <TableRow>
          <TableHeader scope="col">#</TableHeader>
          <TableHeader scope="col">Frame</TableHeader>
          <TableHeader scope="col">Segment</TableHeader>
          <TableHeader scope="col">Attempts</TableHeader>
          {#if columns(table).length}
            {#each columns(table) as name (name)}
              <TableHeader scope="col" class="mono">{name}</TableHeader>
            {/each}
          {:else if anyChecked(table)}
            <TableHeader scope="col">Measures</TableHeader>
          {/if}
          <TableHeader scope="col">
            <span class="bx--visually-hidden">Actions</span>
          </TableHeader>
        </TableRow>
      </TableHead>
      <TableBody>
        {#each table.rows as row (row.index)}
          {const action = $derived(repairFor(table, row))}
          <TableRow data-segment={row.index}>
            <TableCell>{row.index}</TableCell>
            <TableCell>
              {#if row.thumb}
                <video
                  {@attach fromAction(lazy, () =>
                    thumbSrc(fileUrl(row.thumb!.file), row.thumb!),
                  )}
                  preload="metadata"
                  muted
                  playsinline
                  onloadedmetadata={(e) => seekByFraction(e, row)}
                  title="{row.name} - frame {row.startFrame}"
                ></video>
              {:else}
                <span class="muted">no file</span>
              {/if}
            </TableCell>
            <TableCell>
              <span class="mono">{row.name.replace(' (repaired)', '')}</span>
              {#if row.repaired}<span class="muted">(repaired)</span>{/if}
              {#if row.resumed}<span class="muted">resumed</span>{/if}
              <span class="frames mono">
                frames {row.startFrame}–{row.startFrame + row.numFrames - 1}
              </span>
            </TableCell>
            <TableCell>
              <span class="mono">{attemptsText(row)}</span>
              {#if row.keptSeed !== null}
                <span class="seed">
                  kept seed <span class="mono">{row.keptSeed}</span>
                </span>
              {/if}
            </TableCell>
            {#if row.measureState === 'recorded' && Object.keys(row.measures).length}
              {#each columns(table) as name (name)}
                {const cell = $derived(row.measures[name])}
                <TableCell class="measure {cell?.verdict ?? ''}">
                  {#if cell}
                    <span class="mono">{measureText(cell)}</span>
                    <Tag size="sm" type={VERDICTS[cell.verdict] ?? 'gray'}>
                      {cell.verdict}
                    </Tag>
                  {:else}
                    <span class="muted">-</span>
                  {/if}
                </TableCell>
              {/each}
            {:else if row.measureState !== 'unchecked' && (columns(table).length || anyChecked(table))}
              <TableCell
                class="muted not-recorded"
                colspan={Math.max(columns(table).length, 1)}
              >
                {measureLabel(row)}
              </TableCell>
            {:else if columns(table).length || anyChecked(table)}
              <TableCell colspan={Math.max(columns(table).length, 1)}
              ></TableCell>
            {/if}
            <TableCell>
              <Button
                kind="tertiary"
                size="small"
                disabled={!action.enabled}
                title={action.enabled
                  ? `open ${action.workflow} with this segment filled in - nothing runs until you press Run`
                  : action.reason}
                onclick={() => repair(table, row)}
              >
                Repair this segment
              </Button>
              {#if !action.enabled}<span class="reason muted">
                  {action.reason}
                </span>{/if}
            </TableCell>
          </TableRow>
        {/each}
      </TableBody>
    </Table>
  </Tile>
{/each}

<style>
  h2 {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: var(--cds-spacing-03);
  }
  .step {
    font-weight: normal;
  }
  .planned {
    margin-left: auto;
    font-size: var(--cds-body-compact-01-font-size);
    font-weight: normal;
    color: var(--cds-text-secondary);
  }
  .mono {
    font-family: var(--cds-code-01-font-family);
  }
  video {
    display: block;
    width: 112px;
    aspect-ratio: 16 / 9;
    object-fit: cover;
  }
  .frames,
  .seed,
  .reason {
    display: block;
  }
  .continue {
    margin-block: var(--cds-spacing-03);
  }
</style>
