<script lang="ts">
  import Fold from '../ui/Fold.svelte'
  import Check from '@lucide/svelte/icons/check'
  import Circle from '@lucide/svelte/icons/circle'
  import { Spinner } from '../kit/spinner'
  import Meter from '../ui/Meter.svelte'
  import type { StepProgress } from '../progress'
  import { formatApprox, formatDuration } from '../format'

  // The Progress panel: one row per step the run will take, the running
  // one carrying its denoise bar, ETA and phase. Once the run is over the
  // panel is one line - how many steps finished and the time it took - with
  // the list behind it
  let {
    steps,
    finishedSteps,
    listStep,
    running,
    progress,
    etaSeconds,
    stall = null,
    took = null,
  }: {
    steps: string[]
    finishedSteps: string[]
    listStep: string | undefined
    running: boolean
    progress: StepProgress
    etaSeconds: number | null
    stall?: { phase: string; seconds: number } | null
    /** Seconds the finished run took, when it says */
    took?: number | null
  } = $props()

  const denoise = $derived(progress.denoise)
  const done = $derived(steps.filter((s) => finishedSteps.includes(s)).length)
  const activeStep = $derived(
    running && listStep && steps.includes(listStep) ? listStep : null,
  )
  const counted = $derived(
    denoise
      ? [
          `${denoise.step}${denoise.total_steps ? ` / ${denoise.total_steps}` : ''}`,
          etaSeconds !== null &&
            `${formatApprox(etaSeconds)} left in this step`,
        ]
          .filter(Boolean)
          .join(' · ')
      : '',
  )
</script>

<h2>Progress</h2>
{#if running}
  {@render list()}
  {#if activeStep}
    <!-- Indeterminate while the step counts nothing -->
    <Meter
      label={activeStep}
      value={denoise?.total_steps ? denoise.step : null}
      max={denoise?.total_steps || undefined}
      note={counted}
    />
    <!-- The counter tells the generating story on its own; every
         other phase is time the bar cannot account for -->
    {#if progress.label && (!denoise || progress.phase !== 'generating')}
      <p class="muted" title="what this step is doing now">{progress.label}</p>
    {/if}
    {#if stall}
      <p
        class="warn"
        title="the engine reports no progress event - long silences are normal for some models"
      >
        no event for {formatDuration(stall.seconds)} in {stall.phase}
      </p>
    {/if}
  {/if}
{:else}
  <Fold
    data-testid="job-steps"
    summary="{done} of {steps.length} steps{took === null
      ? ''
      : ` · ${formatDuration(took)}`}"
  >
    {@render list()}
  </Fold>
{/if}

{#snippet list()}
  <ol class="mt-1 space-y-1">
    {#each steps as step (step)}
      {const state = $derived(
        finishedSteps.includes(step)
          ? 'done'
          : step === activeStep
            ? 'now'
            : 'to come',
      )}
      <li
        class="flex items-center gap-2"
        data-state={state}
        aria-current={state === 'now' ? 'step' : undefined}
      >
        {#if state === 'done'}<Check size={14} class="text-success" />
        {:else if state === 'now'}<Spinner
            class="text-running size-3.5"
            aria-label="running"
            role="img"
          />
        {:else}<Circle size={14} class="text-muted-foreground/50" />{/if}
        <span class={['font-mono text-xs', state === 'to come' && 'muted']}>
          {step}
        </span>
      </li>
    {/each}
  </ol>
{/snippet}
