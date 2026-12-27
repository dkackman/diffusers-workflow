<script lang="ts">
  import * as Table from '../kit/table'
  import { Badge } from '../kit/badge'
  import IconButton from '../ui/IconButton.svelte'
  // One job, a row of the Jobs table: its picture, state, workflow, prompt and
  // note, the tags that say where it came from, and under them its id, which
  // never truncates - it is what tells two runs of one workflow apart.
  import ChevronDown from '@lucide/svelte/icons/chevron-down'
  import ChevronUp from '@lucide/svelte/icons/chevron-up'
  import ChevronsUp from '@lucide/svelte/icons/chevrons-up'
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
              icon: ChevronsUp,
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

<Table.Row
  class={job.status === 'running' ? 'jobrow row-live' : 'jobrow'}
  title={job.historical
    ? 'finished before this server started - loaded from history'
    : undefined}
>
  <Table.Cell class="c-proof">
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
  </Table.Cell>
  <Table.Cell class="c-job">
    <div class="namecol">
      <div class="name">
        <a class="jobname" href={wsHref(job.workspace, 'jobs', job.id)}>
          {workflowName(job)}
        </a>
        {#each tags as tag (tag.title)}
          <div title={tag.title}>
            <Badge variant="outline" class="text-muted-foreground font-normal">
              {tag.text}
            </Badge>
          </div>
        {/each}
        {#if moves.length}
          <span class="qmove">
            {#each moves as { way, icon, tip, words } (way)}
              <IconButton
                {icon}
                title={tip}
                onclick={() => onmove(job.id, way)}
                aria-busy={busyId === job.id}
                aria-disabled={busyId !== null}
                label="move {job.id} {words}"
              />
            {/each}
          </span>
        {/if}
      </div>
      <div class="details">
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
    </div>
  </Table.Cell>
  <Table.Cell class="c-state">
    <div class="state">
      <StatusChip status={job.status} />
      {#if percent !== null}
        <span class="num" title="how far its denoise loop is">{percent}%</span>
      {/if}
    </div>
  </Table.Cell>
  <Table.Cell class="c-started">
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
  </Table.Cell>
  <Table.Cell class="c-took">
    <span class="num">{duration}</span>
  </Table.Cell>
</Table.Row>

<style>
  .proof {
    width: 36px;
  }
  .state {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .namecol {
    min-width: 0;
  }
  .name {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0 var(--space-2);
    overflow-wrap: anywhere;
  }
  .jobname {
    font-weight: 500;
  }
  .jobname:hover {
    text-decoration: underline;
    text-underline-offset: 4px;
  }
  /* What it was asked, its note and why it stopped share one line, each
     giving way in turn; the id is the one that is never cut */
  .details {
    display: flex;
    min-width: 0;
    color: var(--muted-foreground);
    font-size: var(--text-xs);
    line-height: 1.5;
  }
  .details > :global(* + *)::before {
    content: '·';
    padding: 0 var(--space-1);
  }
  .line {
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .note {
    font-style: italic;
  }
  .jobid,
  .started {
    flex: none;
    white-space: nowrap;
  }
  .qmove {
    display: inline-flex;
  }
  :global(tr.jobrow > :is(.c-started, .c-took)) {
    color: var(--muted-foreground);
  }
  :global(tr.jobrow > :is(.c-started, .c-took)) {
    white-space: nowrap;
  }
  :global(tr.jobrow > .c-took) {
    text-align: right;
  }
  /* Takes what the other columns leave, so the long lines cut */
  :global(tr.jobrow > .c-job) {
    width: 100%;
    max-width: 0;
  }
  /* A phone has no room for five columns: when and how long go under the
     name (the page hides the headings) */
  @media (max-width: 671px) {
    :global(tr.jobrow) {
      display: grid;
      grid-template-columns: auto minmax(0, 1fr) auto;
      border-bottom: 1px solid var(--border);
    }
    :global(tr.jobrow > td) {
      padding-block: var(--space-1);
    }
    :global(tr.jobrow > .c-proof) {
      grid-row: 1 / span 2;
    }
    :global(tr.jobrow > .c-job) {
      width: auto;
      max-width: none;
    }
    :global(tr.jobrow > .c-started) {
      grid-column: 2;
      font-size: var(--text-xs);
    }
    :global(tr.jobrow > .c-took) {
      font-size: var(--text-xs);
    }
  }
</style>
