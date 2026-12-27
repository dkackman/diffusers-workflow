<script lang="ts">
  import { Button } from 'carbon-components-svelte'
  import Add from 'carbon-icons-svelte/lib/Add.svelte'
  import { SvelteMap } from 'svelte/reactivity'
  import StepEditor from './StepEditor.svelte'
  import { emptyStep, emptyTaskStep, emptyWorkflowStep } from '../editor'
  import { undoToast } from '../destructive'
  import { OPEN_DOCUMENT } from '../editorShell.svelte'
  import { renameStep } from '../stepRename'
  import { notify } from '../toast'
  import type { StepFlow } from '../flow'
  import type { StepModes } from '../stepModes.svelte'
  import type { WorkflowDefinition, WorkflowStep } from '../types'

  // The workflow's steps down a numbered rail, with the controls that add
  // them and set how much of each shows
  let {
    steps = $bindable(),
    workflow = $bindable(),
    modes,
    folder,
    flow,
    problemsByStep,
    stepReferences,
    hovered = $bindable(),
  }: {
    steps: WorkflowStep[] | undefined
    // The whole document: what a step's arguments take from earlier steps,
    // and the variables a rename carries a reference in
    workflow: WorkflowDefinition
    modes: StepModes
    // The folder the workflow saves into, which a sub-workflow step's
    // relative path resolves against
    folder: string
    flow: StepFlow[]
    problemsByStep: Map<number, string[]>
    stepReferences: string[][]
    hovered: string | null
  } = $props()

  /** `name`, or with the first free `-2`, `-3`... suffix when a step has
   * it. Step mode and flow-graph edges are keyed by name - two steps sharing
   * the factory default (e.g. 'generate') would collide in the step modes */
  function freeName(name: string): string {
    const taken = new Set((steps ?? []).map((s) => s.name))
    if (!taken.has(name)) return name
    let n = 2
    while (taken.has(`${name}-${n}`)) n++
    return `${name}-${n}`
  }

  function addStep(kind: string) {
    const step =
      kind === 'task'
        ? emptyTaskStep()
        : kind === 'workflow'
          ? emptyWorkflowStep()
          : emptyStep()
    step.name = freeName(step.name)
    steps = [...(steps ?? []), step]
    modes.mark(step.name, 'full')
  }

  /** Steps renamed in this editor, old name to new: an Undo finds its
   * neighbour by the name it holds now */
  const renamedTo = new SvelteMap<string, string>()
  function currentName(name: string): string {
    for (let hops = 0; renamedTo.has(name) && hops < 50; hops++)
      name = renamedTo.get(name)!
    return name
  }

  /** Removed at once, with an Undo that puts the step back where it was -
   * before the first step that followed it and is still there (renamed or
   * not), else last -
   * under a free name, saying so when that name is not its own */
  function removeStep(index: number) {
    const list = steps ?? []
    const removed = $state.snapshot(list[index])
    const after = list.slice(index + 1).map((s) => s.name)
    steps = list.filter((_, at) => at !== index)
    undoToast(
      `Removed step ${removed.name}`,
      () => {
        const now = steps ?? []
        const step = { ...removed, name: freeName(removed.name) }
        const found = now.findIndex((s) =>
          after.some((name) => currentName(name) === s.name),
        )
        const at = found < 0 ? now.length : found
        steps = [...now.slice(0, at), step, ...now.slice(at)]
        modes.mark(step.name, 'full')
        if (step.name !== removed.name)
          notify.success(`Step ${removed.name} came back as ${step.name}`)
      },
      OPEN_DOCUMENT,
    )
  }

  /** Step `index` called `to`, and every reference to it in the steps, the
   * variables and the presets with it. Each step is changed in place, so its editor -
   * focus, open sections - stays as it was. */
  function rename(index: number, to: string) {
    const list = steps ?? []
    const from = list[index].name
    const result = renameStep(
      $state.snapshot({ ...workflow, steps: list }),
      from,
      to,
    )
    result.workflow.steps?.forEach((next, at) => {
      if (JSON.stringify(next) !== JSON.stringify($state.snapshot(list[at])))
        Object.assign(list[at], next)
    })
    // Everything else the rename rewrote (variables, presets, ...) goes back
    // on the document, so what the toast counts is what the document holds.
    for (const [key, next] of Object.entries(result.workflow)) {
      if (key === 'steps') continue
      if (
        JSON.stringify(next) !== JSON.stringify($state.snapshot(workflow[key]))
      )
        workflow[key] = next
    }
    modes.rename(from, to)
    renamedTo.set(from, to)
    const n = result.count
    const carried =
      n > 0 ? `, and ${n} ${n === 1 ? 'reference' : 'references'} to it` : ''
    notify.success(`Renamed step ${from} to ${to}${carried}`)
  }

  function moveStep(index: number, delta: number) {
    const list = steps ?? []
    const target = index + delta
    if (target < 0 || target >= list.length) return
    ;[list[index], list[target]] = [list[target], list[index]]
  }
</script>

{#if (steps ?? []).length > 1}
  <div class="densityrow">
    <span class="muted">steps</span>
    <span class="flex"></span>
    <Button
      kind="ghost"
      size="small"
      onclick={() => modes.setAll(steps ?? [], 'collapsed')}
    >
      collapse all
    </Button>
    <Button
      kind="ghost"
      size="small"
      onclick={() => modes.setAll(steps ?? [], 'compact')}
    >
      compact all
    </Button>
    <Button
      kind="ghost"
      size="small"
      onclick={() => modes.setAll(steps ?? [], 'full')}
    >
      expand all
    </Button>
  </div>
{/if}

<div class="steps">
  {#each steps ?? [] as step, index (step)}
    <div
      id={'step-' + step.name}
      class={[
        'steprow',
        { flowlit: hovered !== null && step.name === hovered },
      ]}
    >
      <div class="railcell">
        <span
          class="ordinal"
          title={`step ${index + 1} of ${(steps ?? []).length}`}
        >
          {index + 1}
        </span>
      </div>
      <StepEditor
        bind:step={
          () => step,
          (next) => {
            if (steps) steps[index] = next
          }
        }
        {index}
        {workflow}
        count={(steps ?? []).length}
        references={stepReferences[index] ?? []}
        baseFolder={folder}
        mode={modes.of(step)}
        flow={flow[index]}
        problems={problemsByStep.get(index) ?? []}
        onmodechange={(m) => modes.set(step, m)}
        onhover={(n) => (hovered = n)}
        onremove={() => removeStep(index)}
        onmove={(delta) => moveStep(index, delta)}
        onrename={(to) => rename(index, to)}
      />
    </div>
  {/each}
</div>

<div class="addstep">
  <Button
    kind="tertiary"
    size="small"
    icon={Add}
    onclick={() => addStep('pipeline')}
    title="add a step that runs a diffusers pipeline"
  >
    pipeline step
  </Button>
  <Button
    kind="tertiary"
    size="small"
    icon={Add}
    onclick={() => addStep('task')}
    title="add a utility step - upscaling, segmentation, captioning, frame tools"
  >
    task step
  </Button>
  <Button
    kind="tertiary"
    size="small"
    icon={Add}
    onclick={() => addStep('workflow')}
    title="add a step that runs another workflow file with mapped arguments"
  >
    sub-workflow step
  </Button>
</div>

<style>
  .addstep {
    display: flex;
    flex-wrap: wrap;
    gap: var(--cds-spacing-03);
  }
  .densityrow {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-03);
  }

  .steps {
    display: flex;
    flex-direction: column;
    gap: var(--cds-spacing-04);
  }
  .steprow {
    display: grid;
    grid-template-columns: 28px minmax(0, 1fr);
    gap: 0 var(--cds-spacing-03);
  }
  .railcell {
    position: relative;
    display: flex;
    justify-content: center;
  }
  /* the connecting line - drawn per row so it spans the gaps too */
  .steprow:not(:last-child) .railcell::before {
    content: '';
    position: absolute;
    top: 26px;
    bottom: calc(-1 * var(--cds-spacing-04));
    width: 2px;
    background: color-mix(in srgb, var(--cds-interactive) 35%, transparent);
  }
  .ordinal {
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: var(--cds-interactive);
    color: var(--cds-text-on-color);
    font-size: var(--cds-label-01-font-size);
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: var(--cds-spacing-03);
    z-index: 1;
  }
  .steprow.flowlit > :global(:last-child) {
    outline: 2px solid var(--cds-border-interactive);
  }
</style>
