<script lang="ts">
  import {
    Button,
    Checkbox,
    Layer,
    Select,
    SelectItem,
    TextInput,
    Tile,
  } from 'carbon-components-svelte'
  import Suggest from '../ui/Suggest.svelte'
  import { editorLists } from '../editorLists.svelte'
  import TrashCan from 'carbon-icons-svelte/lib/TrashCan.svelte'
  import ArgumentsEditor from './ArgumentsEditor.svelte'
  import QuantizationEditor from './QuantizationEditor.svelte'
  import type { PipelineComponent } from '../types'

  let {
    slot,
    component = $bindable(),
    suggestions = [],
    onremove,
  }: {
    slot: string
    component: PipelineComponent
    suggestions?: readonly string[]
    onremove: () => void
  } = $props()

  const uid = $props.id()

  // The schema requires these blocks; older hand-written files may omit one.
  // Initialized in setup (runs once) rather than an effect - an effect would
  // subscribe itself to the properties it writes
  component.configuration ??= { component_type: '' }
  component.from_pretrained_arguments ??= {}

  const groupOffload = $derived(component.group_offload ?? null)

  function toggleGroupOffload(enabled: boolean) {
    if (enabled) {
      component.group_offload = component.group_offload ?? {
        offload_type: 'leaf_level',
        use_stream: true,
      }
    } else {
      delete component.group_offload
    }
  }
</script>

<Layer>
  <Tile>
    <div class="component">
      <div class="bar">
        <strong>{slot}</strong>
        <span class="flex"></span>
        <Button
          kind="ghost"
          size="small"
          icon={TrashCan}
          iconDescription="remove component"
          onclick={onremove}
        />
      </div>

      {#if component.configuration && component.from_pretrained_arguments}
        {const configuration = $derived(component.configuration)}
        {const pretrained = $derived(component.from_pretrained_arguments)}
        <Suggest
          labelText="class"
          id={`${uid}-type`}
          suggestions={editorLists.modelClasses}
          bind:value={
            () => configuration.component_type ?? '',
            (v) => (configuration.component_type = v)
          }
          placeholder="e.g. FluxTransformer2DModel"
        />

        <TextInput
          labelText="model"
          id={`${uid}-model`}
          bind:value={pretrained.model_name}
          placeholder="org/model or local path"
        />

        <h4>load args</h4>
        <ArgumentsEditor
          bind:args={component.from_pretrained_arguments}
          componentType={configuration.component_type ?? ''}
          target="load"
          hide={['model_name']}
          {suggestions}
        />

        <TextInput
          labelText="device"
          id={`${uid}-device`}
          value={String(configuration.device ?? '')}
          placeholder="pipeline default"
          onchange={(e) => {
            const v = e.currentTarget.value
            if (v) configuration.device = v
            else delete configuration.device
          }}
        />

        <QuantizationEditor bind:component {suggestions} />

        <div class="gofield">
          <Checkbox
            labelText="group offload"
            id={`${uid}-go`}
            bind:checked={() => groupOffload !== null, toggleGroupOffload}
          />
          {#if groupOffload}
            <Select
              labelText="offload type"
              bind:selected={groupOffload.offload_type}
            >
              <SelectItem value="leaf_level" text="leaf_level" />
              <SelectItem value="block_level" text="block_level" />
            </Select>
            <Checkbox
              labelText="use_stream"
              bind:checked={groupOffload.use_stream}
            />
          {/if}
        </div>
      {/if}
    </div>
  </Tile>
</Layer>

<style>
  .component {
    display: grid;
    gap: var(--cds-spacing-05);
  }
  .bar,
  .gofield {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-05);
  }
  h4 {
    margin: 0;
  }
</style>
