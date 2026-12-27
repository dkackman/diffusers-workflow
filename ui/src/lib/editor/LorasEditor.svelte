<script lang="ts">
  import { Button, Tag, TextInput } from 'carbon-components-svelte'
  import { setNumber } from './commit'
  import { catalogFor } from './loraCatalog'
  import { latestOnly } from '../latest'
  import { sleep } from '../poll'
  import { resource } from '../resource.svelte'
  import type { LoraEntry, LoraRow, PipelineBlock } from '../types'
  import Add from 'carbon-icons-svelte/lib/Add.svelte'
  import TrashCan from 'carbon-icons-svelte/lib/TrashCan.svelte'

  let { pipeline = $bindable() }: { pipeline: PipelineBlock } = $props()

  const uid = $props.id()
  const loras = $derived(pipeline.loras ?? [])

  // Catalog suggestions (loraCatalog.ts, catalog-only - never the Hub). Only
  // a literal Hub repo id is asked about: a `variable:` base resolves only
  // for a saved workflow, never for the draft being edited
  const REPO_ID = /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/

  const base = $derived(pipeline.from_pretrained_arguments?.model_name)
  const repo = $derived(
    typeof base === 'string' && REPO_ID.test(base) ? base : undefined,
  )
  const partitionValue = $derived(pipeline.from_pretrained_arguments?.workflow)
  // A reference (`variable:...`) is not a partition the server can filter by
  const partition = $derived(
    typeof partitionValue === 'string' &&
      partitionValue !== '' &&
      !partitionValue.includes(':')
      ? partitionValue
      : undefined,
  )

  // Asked 300 ms after the repo stops changing, and again when a LoRA is
  // saved or deleted anywhere (the loras feed)
  const typing = latestOnly()
  let gone = false
  $effect(() => () => (gone = true))
  const catalogRead = resource(
    async (): Promise<LoraRow[]> => {
      const [model, workflow] = [repo, partition]
      const current = typing()
      if (!model) return []
      await sleep(300)
      return current() && !gone ? catalogFor(model, workflow) : []
    },
    { watch: ['loras'] },
  )
  const catalog = $derived(catalogRead.data ?? [])
  const catalogState = $derived(repo ? catalogRead.status : 'idle')

  function isAdded(row: LoraRow) {
    return loras.some(
      (lora) =>
        lora.model_name === row.model_name &&
        (lora.weight_name ?? undefined) === (row.weight_name ?? undefined),
    )
  }

  function addFromCatalog(row: LoraRow) {
    const item: LoraEntry = { model_name: row.model_name }
    if (row.weight_name) item.weight_name = row.weight_name
    if (row.revision) item.revision = row.revision
    item.scale = row.scale?.default ?? 1.0
    pipeline.loras = [...(pipeline.loras ?? []), item]
  }

  function describeScale(row: LoraRow) {
    if (!row.scale) return ''
    const range = row.scale.range
    return range
      ? `scale ${row.scale.default} (${range[0]}–${range[1]})`
      : `scale ${row.scale.default}`
  }

  function describePartition(row: LoraRow) {
    const value = row.workflow
    if (value === null || value === undefined) return ''
    return `workflow: ${Array.isArray(value) ? value.join(', ') : value}`
  }

  function add() {
    pipeline.loras = [...(pipeline.loras ?? []), { model_name: '', scale: 1.0 }]
  }

  function remove(index: number) {
    pipeline.loras?.splice(index, 1)
    if (pipeline.loras?.length === 0) delete pipeline.loras
  }
</script>

<div class="loras">
  <section class="catalog" aria-label="From the catalog">
    <h4>From the catalog</h4>
    {#if !repo}
      <p class="note">Catalog suggestions need a literal model repo.</p>
    {:else if catalogState === 'error'}
      <p class="note">Catalog suggestions are unavailable right now.</p>
    {:else if catalogState !== 'ready'}
      <p class="note">Loading catalog suggestions…</p>
    {:else if catalogState === 'ready' && catalog.length === 0}
      <p class="note">No catalog LoRAs for {repo}.</p>
    {:else if catalogState === 'ready'}
      <ul>
        {#each catalog as row (row.name)}
          {const added = $derived(isAdded(row))}
          <li class="suggestion">
            <div class="text">
              <div class="title">
                <span class="name">{row.name}</span>
                <Tag
                  size="sm"
                  type={row.status === 'proven' ? 'green' : 'gray'}
                >
                  {row.status}
                </Tag>
                {#if describeScale(row)}
                  <span class="meta">{describeScale(row)}</span>
                {/if}
                {#if !partition && describePartition(row)}
                  <span class="meta partition">{describePartition(row)}</span>
                {/if}
              </div>
              <div class="description">{row.description}</div>
              <div class="meta">Use when: {row.use_when}</div>
              {#if row.trigger}
                <div class="meta">Trigger: <code>{row.trigger}</code></div>
              {/if}
            </div>
            <Button
              kind="ghost"
              size="small"
              icon={added ? undefined : Add}
              disabled={added}
              onclick={() => addFromCatalog(row)}
              title={added
                ? 'this LoRA is already on the step'
                : `add ${row.model_name} to this pipeline`}
              aria-label={added ? `${row.name} added` : `add ${row.name}`}
            >
              {added ? 'added' : 'add'}
            </Button>
          </li>
        {/each}
      </ul>
    {/if}
  </section>

  {#each loras as lora, index (index)}
    {const rowId = $derived(`${uid}-${index}`)}
    {const removeName = $derived(
      lora.model_name ? `remove ${lora.model_name}` : 'remove this LoRA',
    )}
    <div class="row">
      <div class="fields">
        <TextInput
          labelText="Model"
          id="{rowId}-model"
          bind:value={lora.model_name}
          placeholder="org/lora-repo or path"
        />
        <TextInput
          labelText="Weight file"
          id="{rowId}-weight"
          value={lora.weight_name ?? ''}
          placeholder="weight file (optional)"
          onchange={(e) => {
            const v = e.currentTarget.value
            if (v) lora.weight_name = v
            else delete lora.weight_name
          }}
        />
        <TextInput
          labelText="Scale"
          id="{rowId}-scale"
          value={lora.scale ?? ''}
          placeholder="scale"
          onchange={(e) => {
            const input = e.currentTarget
            input.value = setNumber(lora, 'scale', input.value)
          }}
        />
      </div>
      <Button
        kind="ghost"
        size="field"
        icon={TrashCan}
        iconDescription={removeName}
        onclick={() => remove(index)}
      />
      {#if lora.revision}
        <div class="revision">revision <code>{lora.revision}</code></div>
      {/if}
    </div>
  {/each}
  <Button
    kind="tertiary"
    size="small"
    icon={Add}
    onclick={add}
    title="add a LoRA adapter to load onto this pipeline"
  >
    add LoRA
  </Button>
</div>

<style>
  .loras {
    display: grid;
    justify-items: start;
    gap: var(--cds-spacing-05);
  }
  .catalog {
    width: 100%;
  }
  .catalog h4 {
    margin: 0 0 var(--cds-spacing-03);
  }
  .catalog ul {
    margin: 0;
    padding: 0;
    list-style: none;
  }
  .suggestion {
    display: flex;
    gap: var(--cds-spacing-05);
    align-items: flex-start;
    justify-content: space-between;
    border-top: 1px solid var(--cds-border-subtle);
    padding: var(--cds-spacing-03) 0;
  }
  .text {
    min-width: 0;
  }
  .title {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-03);
  }
  .name {
    font-weight: 600;
    overflow-wrap: anywhere;
  }
  .meta,
  .note,
  .revision {
    margin: 0;
    font-size: var(--cds-label-01-font-size);
    color: var(--cds-text-secondary);
  }
  .row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: var(--cds-spacing-03);
    width: 100%;
    align-items: end;
  }
  .fields {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(12rem, 100%), 1fr));
    gap: var(--cds-spacing-05);
  }
  .revision {
    grid-column: 1 / -1;
  }
</style>
