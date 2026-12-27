<script lang="ts">
  import {
    Disclosure,
    ProgressBar,
    ProgressIndicator,
    ProgressStep,
  } from 'carbon-components-svelte'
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
    <ProgressBar
      labelText={activeStep}
      value={denoise?.total_steps ? denoise.step : undefined}
      max={denoise?.total_steps || undefined}
      helperText={counted}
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
  <Disclosure
    align="start"
    data-testid="job-steps"
    summary="{done} of {steps.length} steps{took === null
      ? ''
      : ` · ${formatDuration(took)}`}"
  >
    {@render list()}
  </Disclosure>
{/if}

{#snippet list()}
  <ProgressIndicator
    vertical
    preventChangeOnClick
    currentIndex={activeStep ? steps.indexOf(activeStep) : -1}
  >
    {#each steps as step (step)}
      <ProgressStep label={step} complete={finishedSteps.includes(step)} />
    {/each}
  </ProgressIndicator>
{/snippet}
