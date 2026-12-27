<script lang="ts">
  import Shuffle from 'carbon-icons-svelte/lib/Shuffle.svelte'
  import Package from 'carbon-icons-svelte/lib/Package.svelte'
  import Restart from 'carbon-icons-svelte/lib/Restart.svelte'
  import MagicWand from 'carbon-icons-svelte/lib/MagicWand.svelte'
  import Close from 'carbon-icons-svelte/lib/Close.svelte'
  import StatusChip from '../ui/StatusChip.svelte'
  import { ApiError, api } from '../api'
  import { action } from '../action.svelte'
  import { confirmDialog } from '../confirm.svelte'
  import ActionButton from '../ui/ActionButton.svelte'
  import PageHeader from '../ui/PageHeader.svelte'
  import { go, goCarrying } from '../router.svelte'
  import { WORKFLOW_PREFILL_KEY } from '../workflowPrefill'
  import { BETTER_WORKFLOW, betterOneArguments } from './betterOne'
  import { SECTION_LABELS, wsHref } from '../routes'
  import { workspace } from '../workspace.svelte'
  import { Button, CopyButton, Link } from 'carbon-components-svelte'
  import RerunWithChanges from './RerunWithChanges.svelte'
  import { exportMessage } from './exportMessage'
  import { displayValue } from '../editor'
  import { formatBytes, formatDuration, formatExact } from '../format'
  import Time from '../ui/Time.svelte'
  import { notify } from '../toast'
  import { poll } from '../poll'
  import { elapsed } from '../jobTimes'
  import { serverNow } from '../connection.svelte'
  import { holdKind, holdText } from '../progress'
  import { versionTitle, workflowName } from '../terms'
  import type { JobDetail, LedgerRequest } from '../types'

  // The job page's title row: what ran, its state and identity, and the
  // actions a job offers - cancel while it runs, run again and export after.
  // Null while the job loads, when only the way back is shown
  let {
    job,
    jobId,
    seed,
    runVersion,
    running,
    cancelPending,
    seedVariable,
    rerunOpen = $bindable(false),
    declared = null,
    request = null,
    requestGone = false,
  }: {
    job: JobDetail | null
    jobId: string
    seed: number | undefined
    runVersion: number | undefined
    running: boolean
    cancelPending: boolean
    seedVariable: string | null
    /** Whether Run again with changes is open - the error panel opens it */
    rerunOpen?: boolean
    /** The run's definition's declared variables, for Run again with
     * changes; null while it loads or when it is not on file */
    declared?: Record<string, unknown> | null
    /** The request the job was run for, once read */
    request?: LedgerRequest | null
    /** The server said that request is gone (404) */
    requestGone?: boolean
  } = $props()

  // The request this job was run for (requests ledger) names the link.
  // The page reads it, for this title and its note box alike
  const requestTitle = $derived(request?.title ?? '')

  // What a rerun changed, as the server stored it: absent on a plain rerun
  const overrideKeys = $derived(Object.keys(job?.overrides ?? {}))

  // Start to finish off the job record's own clocks. A running job's
  // figure counts up on a one-second tick; the record only changes when the
  // status does, so it cannot drive the count itself. `now` is the server's
  // clock (its stamps are what it is compared with), and only a started job
  // ticks
  let now = $state(serverNow())
  const counting = $derived(running && !!job?.started_at && !job.finished_at)
  $effect(() => {
    if (!counting) return
    return poll(() => (now = serverNow()), 1000)
  })
  const took = $derived.by(() => {
    if (!job?.started_at) return null
    const end = job.finished_at ?? (running ? now : null)
    return end === null ? null : elapsed(job.started_at, end)
  })

  // The file the job ran names it; the JSON id beside it only when it says
  // something else
  const leaf = $derived(job ? workflowName(job) : jobId)
  const fileName = $derived(job ? workflowName(job) : 'Job')
  const jsonId = $derived(
    job?.workflow && job.workflow !== fileName ? job.workflow : undefined,
  )

  // A rerun failing must say so - the silent button was what made a
  // cache-served rerun so hard to read in the first place
  const rerun = action(
    async (newSeed: boolean) => {
      const ws = job!.workspace
      const next = await api.rerunJob(jobId, { newSeed })
      go('ws', ws, 'jobs', next.id)
    },
    { doing: 'run it again' },
  )

  // A first picture from the SD 1.5 template leads to the same prompt and
  // seed on the model this server prefers: the page opens filled in, and
  // Run is still the user's, after its check shows what that costs here
  const better = $derived(job ? betterOneArguments(job, declared, seed) : null)
  function makeBetter() {
    if (!job || !better) return
    goCarrying(
      ['ws', job.workspace, 'workflows', ...BETTER_WORKFLOW.split('/')],
      {
        [WORKFLOW_PREFILL_KEY]: JSON.stringify({
          workflow: BETTER_WORKFLOW,
          arguments: better,
        }),
      },
    )
  }

  // A cancel loses the work so far, which only matters once there is some
  const CANCEL_ASKS_AFTER_S = 60
  const cancel = action(() => api.cancelJob(jobId), {
    doing: () => `cancel ${leaf}`,
    confirm: () =>
      job?.started_at && elapsed(job.started_at, now) > CANCEL_ASKS_AFTER_S
        ? {
            message: `Cancel ${leaf}? It has run for ${formatDuration(elapsed(job.started_at, now))}; the work so far is lost.`,
            confirmLabel: 'Cancel job',
            cancelLabel: 'Keep running',
            danger: true,
          }
        : null,
  })

  // Export is a copy on the server before it is a download here: the
  // bundle is gathered into the workspace's exports/, then the zip the
  // server builds from it is fetched. The action's busy guard keeps a second
  // click from gathering it twice while the first is still copying media.

  /** The export, or null when one exists and the user kept it. The server
   * keeps one export per job. An existing one is not a failure but a
   * question, and only a 409 asks it - anything else is reported as the
   * error it is. */
  async function exportOrReplace(id: string, workspace: string) {
    try {
      return await api.exportJob(id, workspace)
    } catch (e) {
      if (!(e instanceof ApiError) || e.status !== 409) throw e
    }
    const replace = await confirmDialog(
      'This job has already been exported on the server. Replace that export with a fresh one?',
      { title: 'Replace the export?', confirmLabel: 'Replace', danger: true },
    )
    return replace ? api.exportJob(id, workspace, true) : null
  }

  const exportJob = action(
    async () => {
      const id = jobId
      const result = await exportOrReplace(id, job!.workspace)
      if (!result) return
      const anchor = document.createElement('a')
      anchor.href = api.exportZipUrl(result.zip_url)
      anchor.download = `${id}.zip`
      anchor.click()
      notify.success(exportMessage(result))
    },
    { doing: 'export this job' },
  )

  /** Hover text for the hold, matched to whichever hold it is. */
  function holdTitle(waitingFor: string | null | undefined): string {
    const kind = holdKind(waitingFor)
    if (kind === 'host_ram')
      return "a card is free, but the host can't hold this job beside the running ones yet - it starts when one finishes"
    if (kind === 'cards_busy')
      return 'every card is running a job - this one starts when a card frees up'
    if (kind === 'card_busy')
      return 'this job is pinned to one card, which is running another job - it starts when that card frees up'
    return "why this job hasn't started"
  }
</script>

<PageHeader
  title={fileName}
  secondary={jsonId}
  back={{
    href: wsHref(job?.workspace ?? workspace.current, 'jobs'),
    label: SECTION_LABELS.ws.jobs,
  }}
>
  {#if job}
    <StatusChip status={job.status} />
    <span class="idcopy">
      <code class="muted" title="this job's id">{job.id}</code>
      <CopyButton
        size="sm"
        kind="ghost"
        text={job.id}
        iconDescription="copy job id"
      />
    </span>
    {#if job?.rerun_of}
      <span class="muted">
        rerun of <Link
          inline
          href={wsHref(job.workspace, 'jobs', job.rerun_of)}
        >
          <code>{job.rerun_of}</code>
        </Link>
      </span>
      {#if overrideKeys.length}
        <!-- Its own element beside "rerun of", so a sibling can be added
             without editing it -->
        <code
          class="muted overrides"
          title={Object.entries(job.overrides ?? {})
            .map(([name, value]) => `${name} = ${displayValue(value)}`)
            .join('\n')}
        >
          changed: {overrideKeys.join(', ')}
        </code>
      {/if}
    {/if}
    {#if job.request}
      <span class="muted">
        {#if requestGone}
          <span title="request no longer exists">
            {job.request}{job.item ? ` › ${job.item}` : ''}
          </span>
          <span>request no longer exists</span>
        {:else}
          <Link
            inline
            href={wsHref(job.workspace, 'requests', job.request)}
            title={requestTitle || `request ${job.request}`}
          >
            {job.request}{job.item ? ` › ${job.item}` : ''}
          </Link>
        {/if}
      </span>
    {/if}
    {#if cancelPending}
      <span
        class="muted"
        title="cancel requested - it takes effect once the current model load or task finishes, since neither can be interrupted mid-operation"
      >
        cancelling after current phase…
      </span>
    {/if}
    {#if job.queue_position !== undefined}
      <span class="muted" title="position in the waiting queue">
        #{job.queue_position + 1} in line
      </span>
    {/if}
    {#if job.waiting_for}
      <span class="muted" title={holdTitle(job.waiting_for)}>
        {holdText(job.waiting_for)}
      </span>
    {/if}
    {#if seed !== undefined}
      <code
        class="muted"
        title="the seed this job used - embedded in saved images alongside the recipe"
      >
        seed {seed}
      </code>
    {/if}
    {#if runVersion}
      <!-- The gallery labels this job's files the same way, so "v4" said
           here finds them there -->
      <code class="muted" title={versionTitle(runVersion)}>
        v{runVersion}
      </code>
    {/if}
    {#if job.started_at}
      <code class="muted">
        <Time
          at={job.started_at}
          mode="exact"
          title={`started ${formatExact(job.started_at)}${
            job.finished_at ? `\nfinished ${formatExact(job.finished_at)}` : ''
          }`}
        />
      </code>
    {/if}
    {#if took !== null}
      <code
        class="muted"
        title={job.finished_at
          ? 'start to finish - excludes time queued'
          : 'running for - excludes time queued'}
      >
        {job.finished_at ? 'took' : 'running'}
        {formatDuration(took)}
      </code>
    {/if}
    {#if job.device}
      <code class="muted" title="the card this job ran on">
        Card: {job.device}
      </code>
    {/if}
    {#if job.host_memory_job_peak_committed_mb != null}
      <code
        class="muted"
        title="the whole server process's committed memory at its peak during this job - what the host-RAM gate projects from, not growth caused by this job alone"
      >
        peak host RAM {formatBytes(
          job.host_memory_job_peak_committed_mb * 1024 * 1024,
        )}
      </code>
    {/if}
    {#if job.acknowledged === 'bound'}
      <!-- Whoever queued this bound their go-ahead to a plan; the number
           they quoted is what this run was consented to at -->
      <code
        class="muted"
        title={`queued with a cost acknowledgement bound to the validated plan${
          job.acknowledged_cost?.fingerprint
            ? ` (${job.acknowledged_cost.fingerprint.slice(0, 15)}…)`
            : ''
        }`}
      >
        {job.acknowledged_cost?.minutes != null
          ? `acknowledged at ${job.acknowledged_cost.minutes} min`
          : 'acknowledged'}
      </code>
    {/if}
  {/if}
  {#snippet actions()}{#if job}
      {#if running}
        <ActionButton
          act={cancel}
          icon={Close}
          disabled={cancelPending}
          title={cancelPending
            ? 'cancel already requested - waiting on the current phase'
            : 'stop this job at the next step - models stay cached'}
        >
          {cancelPending ? 'Cancelling…' : 'Cancel'}
        </ActionButton>
      {:else}
        <ActionButton
          act={rerun}
          args={[false]}
          icon={Restart}
          title={seedVariable
            ? 'queue this job again with the same arguments - with the same seed, the step cache serves the files this job already made'
            : 'queue this job again with the same arguments'}
        >
          Run again
        </ActionButton>
        {#if seedVariable}
          <ActionButton
            act={rerun}
            args={[true]}
            icon={Shuffle}
            title="queue it again with a fresh {seedVariable} - a different image, rather than the one this job already made"
          >
            New seed
          </ActionButton>
        {/if}
        {#if better}
          <Button
            kind="tertiary"
            size="small"
            icon={MagicWand}
            data-promotion="better-one"
            onclick={makeBetter}
            title="open the preferred text-to-image workflow with this prompt and seed - it picks the model this server prefers, larger and slower than this one, and nothing runs until you press Run"
          >
            Make a better one
          </Button>
        {/if}
        <RerunWithChanges
          {job}
          {declared}
          {seedVariable}
          bind:open={rerunOpen}
        />
        <ActionButton
          act={exportJob}
          icon={Package}
          title="bundle this job - its realized workflow, manifest, the media it used and made - into the workspace's exports/ on the server, and download it as a zip"
        >
          {exportJob.busy ? 'Exporting…' : 'Export'}
        </ActionButton>
      {/if}
    {/if}{/snippet}
</PageHeader>

<style>
  /* Carbon's copy button is a block: keep it on the id's line */
  .idcopy {
    display: inline-flex;
    align-items: center;
  }
</style>
