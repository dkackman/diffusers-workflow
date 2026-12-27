<script lang="ts">
  import { Button } from '../kit/button'
  import Notice from '../ui/Notice.svelte'
  // A failed job's lead: the step that failed, the reason in plain words, the
  // one thing to do about it, and the engine's own text folded behind Details
  import { action } from '../action.svelte'
  import ActionButton from '../ui/ActionButton.svelte'
  import Details from '../ui/Details.svelte'
  import { serverHref } from '../routes'
  import type { JobDetail } from '../types'
  import { explainJobError } from './jobError'

  let {
    job,
    step,
    onrerun,
    canRerun,
    live,
  }: {
    job: JobDetail
    step: string | null
    onrerun: () => void
    /** Whether the rerun dialog would have fields to change */
    canRerun: boolean
    /** The job failed while this page was open: only then is it announced */
    live: boolean
  } = $props()

  const explained = $derived(explainJobError(job.error ?? ''))
  // The error and the traceback, whole, whatever the lead says
  const engine = $derived(
    [job.error, job.traceback].filter(Boolean).join('\n\n'),
  )
  const rerun = action(async () => onrerun(), { doing: 'open the rerun form' })
</script>

<Notice kind="error" role={live ? 'alert' : undefined} title={explained.title}>
  {#if step}<p>Failed in step <code>{step}</code>.</p>{/if}
  {#if explained.remedy}<p>{explained.remedy}</p>{/if}
  <div class="body">
    {#if explained.action === 'rerun' && canRerun}
      <ActionButton act={rerun} class="self-start">
        Run again with changes…
      </ActionButton>
    {:else if explained.action === 'models'}
      <Button
        variant="outline"
        size="sm"
        class="self-start"
        href={serverHref('models', 'downloaded')}
      >
        Open Models
      </Button>
    {/if}
    <Details summary="Engine detail" detail={engine} />
  </div>
</Notice>

<style>
  .body {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    min-width: 0;
  }
  p {
    overflow-wrap: anywhere;
  }
</style>
