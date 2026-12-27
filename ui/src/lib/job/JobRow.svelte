<script lang="ts">
  import {
    Button,
    Link,
    TableCell,
    TableRow,
    Tag,
  } from 'carbon-components-svelte'
  // One job, a row of the Jobs table: its picture, state, workflow, prompt and
  // note, the tags that say where it came from, and under them its id, which
  // never truncates - it is what tells two runs of one workflow apart.
  import ChevronDown from 'carbon-icons-svelte/lib/ChevronDown.svelte'
  import ChevronUp from 'carbon-icons-svelte/lib/ChevronUp.svelte'
  import UpToTop from 'carbon-icons-svelte/lib/UpToTop.svelte'
  import { formatDuration, formatExact } from '../format'
  import Time from '../ui/Time.svelte'
  import { holdKind, holdText } from '../progress'
  import { elapsed, queueWait } from '../jobTimes'
  import { serverNow } from '../connection.svelte'
  import { firstLine } from '../jobsListing'
  import { wsHref } from '../routes'
  import { versionTitle, workflowName } from '../terms'
  import type { GalleryFile, JobSummary } from '../types'
  import StatusChip from '../ui/StatusChip.svelte'
  import ItemProof from '../request/ItemProof.svelte'

  let {
    job,
    queueSize,
    showWorkspace,
    prompt,
    percent,
    proof,
    onmove,
    busyId = null,
  }: {
    job: JobSummary
    queueSize: number
    showWorkspace: boolean
    /** What the job was asked for; '' when it carried no prompt */
    prompt: string
    /** How far a running job's denoise loop is, in whole percent */
    percent: number | null
    /** The run's proof, listed in this job's workspace; null draws the
     * empty slot, and undefined (another workspace's job) draws none */
    proof: GalleryFile | null | undefined
    onmove: (id: string, way: 'up' | 'down' | 'front') => void
    /** The job whose move is in flight: it is busy, and no move starts
     * until it ends (a click is dropped), so every move button says so */
    busyId?: string | null
  } = $props()

  const requestLabel = $derived(
    job.item ? `${job.request} › ${job.item}` : (job.request ?? ''),
  )
  const wait = $derived(queueWait(job, serverNow()))
  const duration = $derived(
    job.started_at
      ? formatDuration(elapsed(job.started_at, job.finished_at ?? serverNow()))
      : '',
  )
  // The row shows the compact start; hovering gives it to the second, with
  // the finish and any time spent queued
  const times = $derived(
    [
      job.started_at && `started ${formatExact(job.started_at)}`,
      job.finished_at && `finished ${formatExact(job.finished_at)}`,
      wait !== null &&
        wait >= 1 &&
        `waited ${formatDuration(wait)} in the queue`,
    ]
      .filter(Boolean)
      .join('\n'),
  )
  const promptLine = $derived(firstLine(prompt))
  const noteLine = $derived(firstLine(job.note ?? ''))
  const hold = $derived(job.waiting_for ? holdKind(job.waiting_for) : null)
  const holdWords = $derived(
    hold === 'host_ram'
      ? 'host RAM'
      : hold === 'cards_busy'
        ? 'cards busy'
        : hold === 'card_busy'
          ? 'card busy'
          : 'held',
  )
  // Where the job came from and ran, each a tag with its own hover
  const tags = $derived(
    [
      job.run_version && {
        text: `v${job.run_version}`,
        title: versionTitle(job.run_version),
      },
      job.rerun_of && { text: 'rerun', title: `a rerun of ${job.rerun_of}` },
      job.request && {
        text: requestLabel,
        title: `request ${job.request}${job.item ? `, item ${job.item}` : ''}`,
      },
      showWorkspace && { text: job.workspace, title: 'workspace' },
      job.device && { text: job.device, title: 'the card this job ran on' },
      job.acknowledged === 'bound' && {
        text: 'acknowledged',
        title: 'queued with a cost acknowledgement bound to the validated plan',
      },
      job.queue_position !== undefined && {
        text: `#${job.queue_position + 1}`,
        title: 'position in the waiting queue',
      },
    ].filter((tag) => !!tag),
  )
  // The moves that go somewhere from where the job stands
  const moves = $derived.by(() => {
    const at = job.queue_position
    if (at === undefined) return []
    return [
      ...(at > 0
        ? [
            {
              way: 'front' as const,
              icon: UpToTop,
              tip: 'run this job next',
              words: 'to the front of the queue',
            },
            {
              way: 'up' as const,
              icon: ChevronUp,
              tip: 'move up one place',
              words: 'up one place',
            },
          ]
        : []),
      ...(at < queueSize - 1
        ? [
            {
              way: 'down' as const,
              icon: ChevronDown,
              tip: 'move down one place',
              words: 'down one place',
            },
          ]
        : []),
    ]
  })
</script>

<TableRow
  class={job.status === 'running' ? 'jobrow row-live' : 'jobrow'}
  title={job.historical
    ? 'finished before this server started - loaded from history'
    : undefined}
>
  <TableCell class="c-proof">
    <div class="proof">
      {#if proof !== undefined}
        <ItemProof
          output={proof && { name: proof.name, kind: proof.kind }}
          state={job.status}
          workspace={job.workspace}
          alt=""
          size="cover"
        />
      {/if}
    </div>
  </TableCell>
  <TableCell class="c-state">
    <div class="state">
      <StatusChip status={job.status} />
      {#if percent !== null}
        <span class="num" title="how far its denoise loop is">{percent}%</span>
      {/if}
    </div>
  </TableCell>
  <TableCell class="c-job">
    <div class="namecol">
      <div class="name">
        <Link href={wsHref(job.workspace, 'jobs', job.id)}>
          {workflowName(job)}
        </Link>
        {#each tags as tag (tag.title)}
          <div title={tag.title}>
            <Tag type="outline" size="sm">{tag.text}</Tag>
          </div>
        {/each}
        {#if moves.length}
          <span class="qmove">
            {#each moves as { way, icon, tip, words } (way)}
              <Button
                kind="ghost"
                size="small"
                {icon}
                iconDescription={tip}
                onclick={() => onmove(job.id, way)}
                aria-busy={busyId === job.id}
                aria-disabled={busyId !== null}
                aria-label="move {job.id} {words}"
              />
            {/each}
          </span>
        {/if}
      </div>
      {#if promptLine}
        <span class="line prompt" title={prompt}>{promptLine}</span>
      {/if}
      {#if noteLine}
        <span class="line note" title={job.note ?? ''}>{noteLine}</span>
      {/if}
      {#if job.reason}
        <span class="line reason" title={job.reason}>{job.reason}</span>
      {/if}
      <code class="jobid">{job.id}</code>
    </div>
  </TableCell>
  <TableCell class="c-started">
    {#if job.status === 'queued'}
      <span
        class="started"
        title={job.created_at
          ? `queued ${formatExact(job.created_at)} - time spent waiting for a card`
          : 'time spent waiting for a card'}
      >
        waiting {wait === null ? '' : formatDuration(wait)}
      </span>
      {#if job.waiting_for}
        <span title={holdText(job.waiting_for)}>· {holdWords}</span>
      {/if}
    {:else}
      <span class="started" title={times}>
        {#if job.started_at}<Time
            at={job.started_at}
            title={times}
          />{:else}—{/if}
      </span>
    {/if}
  </TableCell>
  <TableCell class="c-took">
    <span class="num">{duration}</span>
  </TableCell>
</TableRow>

<style>
  .proof {
    width: 48px;
    margin-block: var(--cds-spacing-03);
  }
  .state {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
  }
  .namecol {
    display: flex;
    flex-direction: column;
    min-width: 0;
    margin-block: var(--cds-spacing-03);
  }
  .name {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0 var(--cds-spacing-02);
    overflow-wrap: anywhere;
  }
  /* One line each; the id is the one that is never cut */
  .line {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .note {
    font-style: italic;
  }
  .jobid,
  .started {
    white-space: nowrap;
  }
  .qmove {
    display: inline-flex;
  }
  /* A phone has no room for five columns: the row's cells stack beside
     its picture (the page hides the headings) */
  @media (max-width: 671px) {
    :global(tr.jobrow) {
      display: grid;
      grid-template-columns: auto auto minmax(0, 1fr);
      height: auto;
      border-bottom: 1px solid var(--cds-border-subtle);
    }
    :global(tr.jobrow > td) {
      height: auto;
      border: 0;
    }
    :global(tr.jobrow > .c-proof) {
      grid-row: 1 / span 3;
    }
    :global(tr.jobrow > :is(.c-state, .c-job)) {
      grid-column: 2 / -1;
    }
  }
</style>
