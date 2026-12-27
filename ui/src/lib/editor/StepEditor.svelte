<script lang="ts">
  import {
    Button,
    FormHelperText,
    Select,
    SelectItem,
    Tag,
    TextArea,
    TextInput,
    Tile,
  } from 'carbon-components-svelte'
  import { onDestroy } from 'svelte'
  import Suggest from '../ui/Suggest.svelte'
  import Segmented from '../ui/Segmented.svelte'
  import { editorLists } from '../editorLists.svelte'
  import ChevronDown from 'carbon-icons-svelte/lib/ChevronDown.svelte'
  import ChevronRight from 'carbon-icons-svelte/lib/ChevronRight.svelte'
  import ChevronUp from 'carbon-icons-svelte/lib/ChevronUp.svelte'
  import TrashCan from 'carbon-icons-svelte/lib/TrashCan.svelte'
  import WarningAlt from 'carbon-icons-svelte/lib/WarningAlt.svelte'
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

<Tile class="step">
  <div class="bar">
    <Button
      kind="ghost"
      size="small"
      icon={mode === 'collapsed' ? ChevronRight : ChevronDown}
      iconDescription={mode === 'collapsed'
        ? 'expand this step'
        : 'collapse this step'}
      onclick={toggleCollapsed}
    />
    <div class="stepname">
      <TextInput
        class="name"
        hideLabel
        labelText="step name - how later steps reference this one"
        title="step name - how later steps reference this one"
        size="sm"
        value={step.name}
        onchange={(e) => rename(e.currentTarget)}
        oninput={() => (nameProblem = null)}
        invalid={!!nameProblem}
        invalidText={nameProblem ?? ''}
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
        <Tag size="sm" type="blue">← {producer}</Tag>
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
        <Tag size="sm" type="green">→ {consumer}</Tag>
      </span>
    {/each}
    {#if mode === 'collapsed'}
      <span class="muted summary" title={digest.summary}>{digest.summary}</span>
    {/if}
    <span class="flex"></span>
    {#if mode !== 'collapsed'}
      <Segmented
        size="sm"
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
    <Button
      kind="ghost"
      size="small"
      icon={ChevronUp}
      iconDescription="move up"
      disabled={index === 0}
      onclick={() => onmove(-1)}
    />
    <Button
      kind="ghost"
      size="small"
      icon={ChevronDown}
      iconDescription="move down"
      disabled={index === count - 1}
      onclick={() => onmove(1)}
    />
    <Button
      kind="ghost"
      size="small"
      icon={TrashCan}
      iconDescription="remove step"
      onclick={onremove}
    />
  </div>

  {#each problems as problem (problem)}
    <p class="stepwarn warn"><WarningAlt /> {problem}</p>
  {/each}
  {#if flow && flow.resolvedRefs > 1}
    <FormHelperText class="cartesian">
      {flow.resolvedRefs} previous_result inputs - iterations multiply (every combination
      runs)
    </FormHelperText>
  {/if}

  {#if mode === 'compact'}
    <StepDigestList lines={digest.lines} onopen={openFull} />
  {:else if mode === 'full'}
    {#if step.pipeline}
      <div class="grid">
        <Suggest
          labelText="pipeline"
          id={'ct-' + index}
          suggestions={editorLists.pipelines}
          bind:value={
            () => configuration.component_type ?? '',
            (v) => setConfiguration('component_type', v)
          }
          placeholder="e.g. FluxPipeline"
        />

        <TextInput
          labelText="model"
          id={'model-' + index}
          value={pretrained.model_name ?? ''}
          oninput={(e) => setPretrained('model_name', e.currentTarget.value)}
          placeholder="org/model-name or local path"
        />

        <!-- value + onchange, not bind:value: binding an unset dtype would
             write the first option back on mount and mark the step unsaved -->
        <Select
          labelText="dtype"
          id={'dtype-' + index}
          selected={pretrained.torch_dtype ?? ''}
          onchange={(e) => {
            const v = e.currentTarget.value
            if (v) setPretrained('torch_dtype', v)
            else delete step.pipeline?.from_pretrained_arguments?.torch_dtype
          }}
        >
          <SelectItem value="" text="default" />
          {#each optionsWith(TORCH_DTYPES, pretrained.torch_dtype) as dtype (dtype)}<SelectItem
              value={dtype}
              text={dtype}
            />{/each}
        </Select>

        <Select
          labelText="offload"
          id={'offload-' + index}
          selected={configuration.offload ?? ''}
          onchange={(e) => {
            const v = e.currentTarget.value
            if (v) setConfiguration('offload', v)
            else delete step.pipeline?.configuration?.offload
          }}
        >
          <SelectItem value="" text="none (resident)" />
          {#each OFFLOAD_MODES as mode (mode)}<SelectItem
              value={mode}
              text={mode}
            />{/each}
        </Select>

        <Select
          labelText="save as"
          id={'result-' + index}
          selected={step.result?.content_type ?? ''}
          onchange={(e) => {
            const v = e.currentTarget.value
            if (v) step.result = { ...(step.result ?? {}), content_type: v }
            else delete step.result
          }}
        >
          <SelectItem value="" text="don't save" />
          {#each contentTypeOptions(step.result?.content_type) as contentType (contentType)}<SelectItem
              value={contentType}
              text={contentType}
            />{/each}
        </Select>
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
          labelText="command"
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
          labelText="path"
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
      <FormHelperText>
        map the child's variables to values or references, e.g.
        previous_result:gen
      </FormHelperText>
    {:else}
      <div class="raw">
        <TextArea
          labelText={kind}
          helperText="{kind} steps are edited as JSON - changes apply on blur"
          rows={8}
          bind:value={rawDraft}
          onchange={applyRaw}
          invalid={!!rawError}
          invalidText={rawError ?? ''}
        />
      </div>
    {/if}
  {/if}
</Tile>

<style>
  .bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-03);
  }
  .stepname {
    flex: 1 1 8rem;
    max-width: 16rem;
  }
  .kind,
  .summary {
    font-size: var(--cds-label-01-font-size);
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
    gap: var(--cds-spacing-05);
    margin-top: var(--cds-spacing-05);
  }
  h3 {
    margin: var(--cds-spacing-06) 0 var(--cds-spacing-05);
  }
  .raw {
    margin-top: var(--cds-spacing-05);
  }
  .stepwarn {
    display: flex;
    align-items: center;
    gap: var(--cds-spacing-03);
    margin-top: var(--cds-spacing-03);
  }
</style>
