<script lang="ts">
  import BackendItems from './BackendItems.svelte'
  import { Button } from '../kit/button'
  import CheckField from '../ui/CheckField.svelte'
  import SelectField from '../ui/SelectField.svelte'
  import TextField from '../ui/TextField.svelte'
  import Fold from '../ui/Fold.svelte'
  import Suggest from '../ui/Suggest.svelte'
  import { editorLists } from '../editorLists.svelte'
  import { attentionBackends } from '../attentionBackends.svelte'
  import Box from '@lucide/svelte/icons/box'
  import Layers from '@lucide/svelte/icons/layers'
  import Timer from '@lucide/svelte/icons/timer'
  import Zap from '@lucide/svelte/icons/zap'
  import ArgumentsEditor from './ArgumentsEditor.svelte'
  import ComponentEditor from './ComponentEditor.svelte'
  import LorasEditor from './LorasEditor.svelte'
  import { latestOnly } from '../latest'
  import { sleep } from '../poll'
  import { resource } from '../resource.svelte'
  import { slotsFrom } from './componentSlots'
  import {
    ATTENTION_BACKENDS,
    CACHE_TYPES,
    COMPONENT_SLOTS,
    OPTION_KEYS,
    classDescription,
    isReference,
    emptyComponent,
    optionsWith,
    finiteNumber,
  } from '../editor'
  import { setNumber } from './commit'
  import type {
    PipelineBlock,
    PipelineComponent,
    PipelineConfiguration,
  } from '../types'

  // A pipeline step's optional blocks, each a fold that opens on its
  // own when the step sets it or a compact digest line jumped to it
  let {
    pipeline = $bindable(),
    index,
    openSection,
    references,
  }: {
    pipeline: PipelineBlock
    index: number
    openSection: string
    references: string[]
  } = $props()

  // What the fields read. A write that may be the block's first goes
  // through writable(), so it lands on the pipeline, never on this stand-in
  const configuration = $derived<PipelineConfiguration>(
    pipeline.configuration ?? {},
  )

  function writable(): PipelineConfiguration {
    pipeline.configuration ??= {}
    return pipeline.configuration
  }

  // ---- optional blocks: components, loras, scheduler, acceleration ----

  // Any key outside COMPONENT_SLOTS and OPTION_KEYS whose value carries
  // from_pretrained_arguments is a component the engine loads under that name
  const activeSlots = $derived.by(() => {
    if (!pipeline) return []
    const known: readonly string[] = COMPONENT_SLOTS
    const extra = Object.entries(pipeline)
      .filter(
        ([key, value]) =>
          !known.includes(key) &&
          !(OPTION_KEYS as readonly string[]).includes(key) &&
          value !== null &&
          typeof value === 'object' &&
          'from_pretrained_arguments' in value,
      )
      .map(([key]) => key)
    return [...known.filter((slot) => slot in pipeline), ...extra]
  })
  let addSlot = $state('')

  // The pipeline class's own constructor names its components; a modular
  // pipeline or an unknown class keeps the schema's list. Debounced like
  // ArgumentsEditor's: the class name arrives keystroke by keystroke
  const classTyping = latestOnly()
  const classLookup = resource(
    async () => {
      const wanted = pipeline?.configuration?.component_type
      const current = classTyping()
      if (!wanted) return null
      await sleep(300)
      return current() ? classDescription(wanted, 'init') : null
    },
    { watch: [] },
  )
  const pipelineSlots = $derived(
    slotsFrom(
      classLookup.status === 'ready' ? (classLookup.data ?? null) : null,
    ),
  )
  // The class's own list is on its way: say so rather than offer the
  // schema's, which the answer may then narrow
  const slotsLoading = $derived(
    !!pipeline?.configuration?.component_type &&
      classLookup.status === 'loading',
  )
  const offeredSlots = $derived(
    (pipelineSlots ?? [...COMPONENT_SLOTS]).filter(
      (slot) => !activeSlots.includes(slot),
    ),
  )

  function addComponent() {
    if (!addSlot) return
    pipeline[addSlot] = emptyComponent()
    addSlot = ''
  }

  function toggleScheduler(enabled: boolean) {
    if (enabled) {
      pipeline.scheduler = pipeline.scheduler ?? {
        configuration: { scheduler_type: '' },
        from_config_args: {},
      }
    } else {
      delete pipeline.scheduler
    }
  }

  // A scheduler block is a replacement class, a shift on the pipeline's own
  // scheduler, or both (the schema takes either) - H3 sets only a shift
  type SchedulerKey = 'scheduler' | 'audio_scheduler'

  function setSchedulerType(key: SchedulerKey, value: string) {
    const scheduler = pipeline[key]
    if (!scheduler) return
    if (!value) {
      delete scheduler.configuration
    } else if (scheduler.configuration) {
      scheduler.configuration.scheduler_type = value
    } else {
      scheduler.configuration = { scheduler_type: value }
      scheduler.from_config_args = scheduler.from_config_args ?? {}
    }
  }

  function setShift(key: SchedulerKey, raw: string) {
    const scheduler = pipeline[key]
    if (!scheduler) return
    const value = raw.trim()
    if (!value) delete scheduler.shift
    else scheduler.shift = finiteNumber(value) ?? value
  }

  function toggleCache(enabled: boolean) {
    if (enabled) {
      writable().cache ??= {
        type: 'first_block',
        threshold: 0.1,
      }
    } else {
      delete pipeline.configuration?.cache
    }
  }

  // Only complete-looking names - prefixes typed on the way to a real one
  // would each fire a doomed lookup. A scheduler's compatibles never change
  // while the server runs, so the lookup watches nothing
  const typing = latestOnly()
  const schedulerLookup = resource(
    async () => {
      const schedulerType = pipeline?.scheduler?.configuration?.scheduler_type
      const current = typing()
      if (!schedulerType || !schedulerType.endsWith('Scheduler')) return []
      await sleep(300)
      if (!current()) return []
      return (await classDescription(schedulerType, 'init'))?.compatibles ?? []
    },
    { watch: [] },
  )
  const compatibles = $derived(
    schedulerLookup.status === 'ready' ? (schedulerLookup.data ?? []) : [],
  )
</script>

{#snippet schedulerFields(key: SchedulerKey)}
  {const scheduler = $derived(pipeline[key] ?? {})}
  <Suggest
    label="scheduler_type"
    id={`${key}type-${index}`}
    suggestions={editorLists.schedulerClasses}
    bind:value={
      () => scheduler.configuration?.scheduler_type ?? '',
      (v) => setSchedulerType(key, v)
    }
    hint={key === 'scheduler' && compatibles.length
      ? `interchangeable with: ${compatibles.slice(0, 6).join(', ')}${compatibles.length > 6 ? ', …' : ''}`
      : undefined}
    placeholder="the pipeline's own - e.g. FlowMatchEulerDiscreteScheduler"
  />
  <TextField
    label="shift"
    id={`${key}shift-${index}`}
    value={scheduler.shift ?? ''}
    onchange={(e) => setShift(key, e.currentTarget.value)}
    placeholder="number or variable:name"
  />
  {#if scheduler.configuration && scheduler.from_config_args}
    <h4>from_config_args</h4>
    <ArgumentsEditor
      bind:args={scheduler.from_config_args}
      componentType={scheduler.configuration.scheduler_type ?? ''}
      target="init"
      suggestions={references}
    />
  {/if}
{/snippet}

<div class="options">
  <Fold open={activeSlots.length > 0 || openSection === 'components'}>
    {#snippet heading()}<span class="fold">
        <Box /> components
        <span class="muted">({activeSlots.length})</span>
      </span>{/snippet}
    <div class="section">
      {#each activeSlots as slot (slot)}
        {#if pipelineSlots && !pipelineSlots.includes(slot)}
          <span class="warn">
            not a component of {configuration.component_type}
          </span>
        {/if}
        <ComponentEditor
          {slot}
          bind:component={
            () => pipeline[slot] as PipelineComponent,
            (component) => (pipeline[slot] = component)
          }
          suggestions={references}
          onremove={() => delete pipeline[slot]}
        />
      {/each}
      <div class="addrow">
        <!-- The loading label is a block of its own: an attribute or a text
           bound to the lookup would share the effect that sets each fold's
           `open`, and its answer would shut a fold the person just opened -->
        <SelectField label="component to add" bind:value={addSlot}>
          {#if slotsLoading}
            <option value="">reading the pipeline…</option>
          {:else}
            <option value="">add component…</option>
          {/if}
          {#each offeredSlots as slot (slot)}
            <option value={slot}>{slot}</option>
          {/each}
        </SelectField>
        <Button
          variant="outline"
          onclick={addComponent}
          disabled={!addSlot}
          title="declare the selected component on this pipeline"
        >
          add
        </Button>
      </div>
    </div>
  </Fold>

  <Fold open={(pipeline.loras ?? []).length > 0 || openSection === 'loras'}>
    {#snippet heading()}<span class="fold">
        <Layers /> LoRAs
        <span class="muted">({(pipeline.loras ?? []).length})</span>
      </span>{/snippet}
    <div class="section">
      <LorasEditor bind:pipeline />
    </div>
  </Fold>

  <Fold
    open={!!pipeline.scheduler ||
      !!pipeline.audio_scheduler ||
      openSection === 'scheduler'}
  >
    {#snippet heading()}<span class="fold"><Timer /> scheduler</span>{/snippet}
    <div class="section">
      <CheckField
        label="replace scheduler"
        id={'sched-' + index}
        bind:checked={() => !!pipeline.scheduler, toggleScheduler}
      />
      {#if pipeline.scheduler}
        {@render schedulerFields('scheduler')}
      {/if}
      {#if pipeline.audio_scheduler}
        <h4>audio scheduler</h4>
        {@render schedulerFields('audio_scheduler')}
      {/if}
    </div>
  </Fold>

  <Fold
    open={!!configuration.cache ||
      !!configuration.attention_backend ||
      openSection === 'acceleration'}
  >
    {#snippet heading()}<span class="fold"><Zap /> acceleration</span>{/snippet}
    <div class="section">
      <div class="inline-row">
        <CheckField
          label="cache"
          id={'cache-' + index}
          bind:checked={() => !!configuration.cache, toggleCache}
        />
        {#if typeof configuration.cache === 'string'}
          <TextField
            label="cache reference"
            placeholder="a reference, e.g. variable:cache"
            value={configuration.cache}
            onchange={(e) => {
              const v = e.currentTarget.value.trim()
              if (v) configuration.cache = v
              else delete configuration.cache
            }}
          />
        {:else if configuration.cache}
          {const cache = $derived(configuration.cache)}
          <!-- Not bound: a bound select writes its first option into an
             absent type on mount, marking the document unsaved -->
          <SelectField
            label="cache type"
            value={cache.type ?? ''}
            onchange={(e) => (cache.type = e.currentTarget.value)}
          >
            {#if !cache.type}<option value="" disabled>
                choose a type
              </option>{/if}
            {#each optionsWith(CACHE_TYPES, cache.type) as cacheType (cacheType)}<option
                value={cacheType}
              >
                {cacheType}
              </option>{/each}
          </SelectField>
          <TextField
            label="threshold"
            placeholder="threshold"
            value={cache.threshold ?? ''}
            onchange={(e) => {
              const input = e.currentTarget
              input.value = setNumber(cache, 'threshold', input.value)
            }}
          />
        {/if}
      </div>

      {#if attentionBackends.list.length && typeof (configuration.attention_backend ?? '') === 'string' && !isReference(configuration.attention_backend)}
        {const current = $derived(configuration.attention_backend ?? '')}
        <SelectField
          label="attention backend"
          id={'attn-' + index}
          value={current}
          onchange={(e) => {
            if (e.currentTarget.value)
              writable().attention_backend = e.currentTarget.value
            else delete pipeline.configuration?.attention_backend
          }}
        >
          <option value="">pipeline default</option>
          <BackendItems {current} />
        </SelectField>
      {:else}
        <Suggest
          label="attention backend"
          id={'attn-' + index}
          suggestions={ATTENTION_BACKENDS}
          value={configuration.attention_backend ?? ''}
          placeholder="pipeline default"
          onchange={(v) => {
            if (v) writable().attention_backend = v
            else delete pipeline.configuration?.attention_backend
          }}
        />
      {/if}

      <CheckField
        label="prompt weighting"
        id={'pw-' + index}
        bind:checked={
          () => !!configuration.prompt_weighting,
          (on) => {
            if (on) writable().prompt_weighting = true
            else delete pipeline.configuration?.prompt_weighting
          }
        }
      />
    </div>
  </Fold>
</div>

<style>
  .options {
    margin-top: var(--space-4);
    border-top: 1px solid var(--border);
  }
  .options > :global(*) {
    padding-block: var(--space-2);
    border-bottom: 1px solid var(--border);
  }
  .fold {
    display: inline-flex;
    align-items: center;
    gap: var(--space-2);
  }
  .section {
    display: grid;
    gap: var(--space-4);
  }
  .addrow,
  .inline-row {
    display: flex;
    flex-wrap: wrap;
    align-items: end;
    gap: var(--space-4);
  }
  .addrow {
    max-width: 24rem;
    flex-wrap: nowrap;
  }
  h4 {
    margin: 0;
  }
</style>
