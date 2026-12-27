<script lang="ts">
  import { Badge } from '../kit/badge'
  import AreaField from '../ui/AreaField.svelte'
  import Box from '../ui/Box.svelte'
  import IconButton from '../ui/IconButton.svelte'
  import SelectField from '../ui/SelectField.svelte'
  import TextField from '../ui/TextField.svelte'
  import { onDestroy } from 'svelte'
  import Suggest from '../ui/Suggest.svelte'
  import Segmented from '../ui/Segmented.svelte'
  import { editorLists } from '../editorLists.svelte'
  import ChevronDown from '@lucide/svelte/icons/chevron-down'
  import ChevronRight from '@lucide/svelte/icons/chevron-right'
  import ChevronUp from '@lucide/svelte/icons/chevron-up'
  import Trash2 from '@lucide/svelte/icons/trash-2'
  import TriangleAlert from '@lucide/svelte/icons/triangle-alert'
  import ArgumentsEditor from './ArgumentsEditor.svelte'
  import PipelineOptions from './PipelineOptions.svelte'
  import StepDigestList from './StepDigestList.svelte'
  import MappingEditor from './MappingEditor.svelte'
  import { latestOnly } from '../latest'
  import { sleep } from '../poll'
  import { resource } from '../resource.svelte'
  import { subWorkflowPath, workflowVariables } from './workflowFile'
  import { stepDigest } from '../digest'
  import {
    contentTypeOptions,
    OFFLOAD_MODES,
    optionsWith,
    TORCH_DTYPES,
  } from '../editor'
  import type { StepFlow } from '../flow'
  import { BUILTIN, reference } from '../references'
  import { earlierResults } from '../referenceField'
  import { stepNameProblem } from '../stepRename'
  import type {
    FromPretrainedArguments,
    PipelineConfiguration,
    WorkflowDefinition,
    WorkflowStep,
  } from '../types'

  let {
    step = $bindable(),
    index,
    count,
    workflow,
    references = [],
    baseFolder = '',
    mode = 'full',
    flow = undefined,
    problems = [],
    onmodechange = undefined,
    onhover = undefined,
    onremove,
    onmove,
    onrename = undefined,
  }: {
    step: WorkflowStep
    index: number
    count: number
    // The document the step belongs to: what its media arguments take
    // from the steps before it
    workflow: WorkflowDefinition
    references?: string[]
    baseFolder?: string
    mode?: 'collapsed' | 'compact' | 'full'
    flow?: StepFlow
    problems?: string[]
    onmodechange?: (mode: 'collapsed' | 'compact' | 'full') => void
    onhover?: (stepName: string | null) => void
    onremove: () => void
    onmove: (delta: number) => void
    // A name the step may take: free, and nothing a reference misreads
    onrename?: (to: string) => void
  } = $props()

  // The name field commits on change; a name it refuses is said under the
  // bar and the field goes back to the name the step keeps
  let nameProblem = $state<string | null>(null)
  function rename(field: HTMLInputElement) {
    const to = field.value
    if (to === step.name) return
    const others = (workflow.steps ?? [])
      .filter((s) => s !== step && s?.name !== step.name)
      .map((s) => s?.name)
    nameProblem = stepNameProblem(to, others)
    if (nameProblem) field.value = step.name
    else onrename?.(to)
  }

  // What a sub-workflow step's path can name: the library's workflows, then
  // the packaged fragments as builtin: names
  const workflowPaths = $derived([
    ...editorLists.workflowFiles,
    ...editorLists.builtinWorkflows.map((name) => reference(BUILTIN, name)),
  ])

  const digest = $derived(stepDigest($state.snapshot(step)))

  // Mode is parent-owned (EditorPage persists it per step name) - every
  // internal change routes through the callback and flows back down
  function setModeInternal(next: 'collapsed' | 'compact' | 'full') {
    // A digest-click's section jump is the one case that should survive
    // the transition - openFull re-applies it right after this call
    openSection = ''
    onmodechange?.(next)
  }

  // The chevron re-opens to whichever expanded state the step last had
  let lastExpanded = $state<'compact' | 'full'>('compact')
  $effect(() => {
    if (mode !== 'collapsed') lastExpanded = mode
  })
  function toggleCollapsed() {
    setModeInternal(mode === 'collapsed' ? lastExpanded : 'collapsed')
  }

  // A compact line clicked open jumps straight to its section in full view
  let openSection = $state('')
  function openFull(section: string) {
    setModeInternal('full')
    openSection = section
  }

  const kind = $derived(
    step.pipeline
      ? 'pipeline'
      : step.task
        ? 'task'
        : step.workflow
          ? 'workflow'
          : step.pipeline_reference
            ? 'pipeline_reference'
            : 'unknown',
  )

  // pipeline_reference steps are edited as raw JSON - everything the
  // editor does not understand survives untouched
  let rawDraft = $state('')
  let rawError = $state('')

  function openRaw() {
    rawDraft = JSON.stringify(step[kind], null, 2)
  }

  function applyRaw() {
    try {
      step[kind] = JSON.parse(rawDraft)
      rawError = ''
    } catch (e) {
      // JSON.parse's own syntax feedback on the author's draft, not engine text
      // eslint-disable-next-line no-restricted-syntax
      rawError = e instanceof Error ? e.message : String(e)
    }
  }

  $effect(() => {
    if (kind !== 'pipeline' && kind !== 'task' && kind !== 'workflow') openRaw()
  })

  // A sub-workflow's argument suggestions are the target's own variables,
  // asked 300 ms after its path stops changing and again when a workflow is
  // saved (workflowFile.ts)
  const typing = latestOnly()
  // A step removed during the pause asks nothing: its editor is gone
  let destroyed = false
  onDestroy(() => (destroyed = true))
  const target = resource(
    async () => {
      const [path, folder] = [step.workflow?.path, baseFolder]
      const current = typing()
      if (!subWorkflowPath(path)) return []
      await sleep(300)
      return current() && !destroyed ? workflowVariables(path, folder) : []
    },
    { watch: ['workflows'] },
  )
  const targetVariables = $derived(
    target.status === 'ready' ? (target.data ?? []) : [],
  )

  // What the fields read. A write goes through the helpers below, which
  // create the block on the step - never into this stand-in
  const configuration = $derived<PipelineConfiguration>(
    step.pipeline?.configuration ?? {},
  )
  const pretrained = $derived<FromPretrainedArguments>(
    step.pipeline?.from_pretrained_arguments ?? {},
  )

  function setConfiguration(key: 'component_type' | 'offload', value: string) {
    const pipeline = step.pipeline
    if (!pipeline) return
    pipeline.configuration ??= {}
    pipeline.configuration[key] = value
  }

  function setPretrained(key: 'model_name' | 'torch_dtype', value: string) {
    const pipeline = step.pipeline
    if (!pipeline) return
    pipeline.from_pretrained_arguments ??= {}
    pipeline.from_pretrained_arguments[key] = value
  }
</script>

<Box class="step">
  <div class="bar">
    <IconButton
      icon={mode === 'collapsed' ? ChevronRight : ChevronDown}
      label={mode === 'collapsed' ? 'expand this step' : 'collapse this step'}
      onclick={toggleCollapsed}
    />
    <div class="stepname">
      <TextField
        class="name"
        hideLabel
        label="step name - how later steps reference this one"
        title="step name - how later steps reference this one"
        value={step.name}
        onchange={(e) => rename(e.currentTarget)}
        oninput={() => (nameProblem = null)}
        error={nameProblem}
      />
    </div>
    <span class="kind muted">{kind}</span>
    {#each flow?.inputs ?? [] as producer (producer)}
      <span
        class="flowchip in"
        role="note"
        onmouseenter={() => onhover?.(producer)}
        onmouseleave={() => onhover?.(null)}
        title={`consumes previous_result:${producer}`}
      >
        <Badge variant="running">← {producer}</Badge>
      </span>
    {/each}
    {#each flow?.consumers ?? [] as consumer (consumer)}
      <span
        class="flowchip out"
        role="note"
        onmouseenter={() => onhover?.(consumer)}
        onmouseleave={() => onhover?.(null)}
        title={`step '${consumer}' consumes this step's result`}
      >
        <Badge variant="success">→ {consumer}</Badge>
      </span>
    {/each}
    {#if mode === 'collapsed'}
      <span class="muted summary" title={digest.summary}>{digest.summary}</span>
    {/if}
    <span class="flex-1"></span>
    {#if mode !== 'collapsed'}
      <Segmented
        label="step detail level"
        value={mode}
        options={[
          {
            value: 'compact',
            label: 'compact',
            title: 'one-line-per-area digest of what this step sets',
          },
          { value: 'full', label: 'full', title: 'every field, editable' },
        ]}
        onselect={(picked) => setModeInternal(picked)}
      />
    {/if}
    <IconButton
      icon={ChevronUp}
      label="move up"
      disabled={index === 0}
      onclick={() => onmove(-1)}
    />
    <IconButton
      icon={ChevronDown}
      label="move down"
      disabled={index === count - 1}
      onclick={() => onmove(1)}
    />
    <IconButton icon={Trash2} label="remove step" onclick={onremove} />
  </div>

  {#each problems as problem (problem)}
    <p class="stepwarn warn"><TriangleAlert /> {problem}</p>
  {/each}
  {#if flow && flow.resolvedRefs > 1}
    <p class="hint cartesian">
      {flow.resolvedRefs} previous_result inputs - iterations multiply (every combination
      runs)
    </p>
  {/if}

  {#if mode === 'compact'}
    <StepDigestList lines={digest.lines} onopen={openFull} />
  {:else if mode === 'full'}
    {#if step.pipeline}
      <div class="grid">
        <Suggest
          label="pipeline"
          id={'ct-' + index}
          suggestions={editorLists.pipelines}
          bind:value={
            () => configuration.component_type ?? '',
            (v) => setConfiguration('component_type', v)
          }
          placeholder="e.g. FluxPipeline"
        />

        <TextField
          label="model"
          id={'model-' + index}
          value={pretrained.model_name ?? ''}
          oninput={(e) => setPretrained('model_name', e.currentTarget.value)}
          placeholder="org/model-name or local path"
        />

        <!-- value + onchange, not bind:value: binding an unset dtype would
             write the first option back on mount and mark the step unsaved -->
        <SelectField
          label="dtype"
          id={'dtype-' + index}
          value={pretrained.torch_dtype ?? ''}
          onchange={(e) => {
            const v = e.currentTarget.value
            if (v) setPretrained('torch_dtype', v)
            else delete step.pipeline?.from_pretrained_arguments?.torch_dtype
          }}
        >
          <option value="">default</option>
          {#each optionsWith(TORCH_DTYPES, pretrained.torch_dtype) as dtype (dtype)}<option
              value={dtype}
            >
              {dtype}
            </option>{/each}
        </SelectField>

        <SelectField
          label="offload"
          id={'offload-' + index}
          value={configuration.offload ?? ''}
          onchange={(e) => {
            const v = e.currentTarget.value
            if (v) setConfiguration('offload', v)
            else delete step.pipeline?.configuration?.offload
          }}
        >
          <option value="">none (resident)</option>
          {#each OFFLOAD_MODES as mode (mode)}<option value={mode}>
              {mode}
            </option>{/each}
        </SelectField>

        <SelectField
          label="save as"
          id={'result-' + index}
          value={step.result?.content_type ?? ''}
          onchange={(e) => {
            const v = e.currentTarget.value
            if (v) step.result = { ...(step.result ?? {}), content_type: v }
            else delete step.result
          }}
        >
          <option value="">don't save</option>
          {#each contentTypeOptions(step.result?.content_type) as contentType (contentType)}<option
              value={contentType}
            >
              {contentType}
            </option>{/each}
        </SelectField>
      </div>

      <h3>arguments</h3>
      <ArgumentsEditor
        bind:args={step.pipeline.arguments}
        componentType={configuration.component_type ?? ''}
        suggestions={references}
        earlier={(kind) => earlierResults(workflow, index, kind)}
      />

      <PipelineOptions
        bind:pipeline={step.pipeline}
        {index}
        {openSection}
        {references}
      />
    {:else if step.task}
      <div class="grid">
        <Suggest
          label="command"
          id={'task-' + index}
          suggestions={editorLists.taskCommands}
          bind:value={
            () => step.task?.command ?? '',
            (v) => {
              if (step.task) step.task.command = v
            }
          }
          placeholder="e.g. upscale"
        />
      </div>
      <h3>arguments</h3>
      <ArgumentsEditor
        bind:args={step.task.arguments}
        componentType={step.task.command ?? ''}
        target="task"
        suggestions={references}
        earlier={(kind) => earlierResults(workflow, index, kind)}
      />
    {:else if step.workflow}
      <div class="grid">
        <Suggest
          label="path"
          id={'wfpath-' + index}
          suggestions={workflowPaths}
          bind:value={
            () => step.workflow?.path ?? '',
            (v) => {
              if (step.workflow) step.workflow.path = v
            }
          }
          placeholder="Other.json, flux/FluxDev.json or builtin:h3_context_ir.json"
        />
      </div>
      <h3>arguments</h3>
      <MappingEditor
        bind:args={step.workflow.arguments}
        suggestions={targetVariables}
        valueSuggestions={references}
      />
      <p class="hint">
        map the child's variables to values or references, e.g.
        previous_result:gen
      </p>
    {:else}
      <div class="raw">
        <AreaField
          label={kind}
          hint="{kind} steps are edited as JSON - changes apply on blur"
          rows={8}
          bind:value={rawDraft}
          onchange={applyRaw}
          error={rawError}
        />
      </div>
    {/if}
  {/if}
</Box>

<style>
  .bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
  }
  .stepname {
    flex: 1 1 8rem;
    max-width: 16rem;
  }
  .kind,
  .summary {
    font-size: var(--text-xs);
  }
  .summary {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  /* As many columns as the step has room for */
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(16rem, 100%), 1fr));
    gap: var(--space-4);
    margin-top: var(--space-4);
  }
  h3 {
    margin: var(--space-5) 0 var(--space-4);
  }
  .raw {
    margin-top: var(--space-4);
  }
  .stepwarn {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    margin-top: var(--space-2);
  }
</style>
