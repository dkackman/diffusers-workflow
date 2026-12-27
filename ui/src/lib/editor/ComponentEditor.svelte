<script lang="ts">
  import Box from '../ui/Box.svelte'
  import CheckField from '../ui/CheckField.svelte'
  import IconButton from '../ui/IconButton.svelte'
  import SelectField from '../ui/SelectField.svelte'
  import TextField from '../ui/TextField.svelte'
  import Suggest from '../ui/Suggest.svelte'
  import { editorLists } from '../editorLists.svelte'
  import Trash2 from '@lucide/svelte/icons/trash-2'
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

<Box class="bg-muted/30">
  <div class="component">
    <div class="bar">
      <strong>{slot}</strong>
      <span class="flex-1"></span>
      <IconButton icon={Trash2} label="remove component" onclick={onremove} />
    </div>

    {#if component.configuration && component.from_pretrained_arguments}
      {const configuration = $derived(component.configuration)}
      {const pretrained = $derived(component.from_pretrained_arguments)}
      <Suggest
        label="class"
        id={`${uid}-type`}
        suggestions={editorLists.modelClasses}
        bind:value={
          () => configuration.component_type ?? '',
          (v) => (configuration.component_type = v)
        }
        placeholder="e.g. FluxTransformer2DModel"
      />

      <TextField
        label="model"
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

      <TextField
        label="device"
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
        <CheckField
          label="group offload"
          id={`${uid}-go`}
          bind:checked={() => groupOffload !== null, toggleGroupOffload}
        />
        {#if groupOffload}
          <SelectField
            label="offload type"
            bind:value={groupOffload.offload_type}
          >
            <option value="leaf_level">leaf_level</option>
            <option value="block_level">block_level</option>
          </SelectField>
          <CheckField
            label="use_stream"
            bind:checked={groupOffload.use_stream}
          />
        {/if}
      </div>
    {/if}
  </div>
</Box>

<style>
  .component {
    display: grid;
    gap: var(--space-4);
  }
  .bar,
  .gofield {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-4);
  }
  h4 {
    margin: 0;
  }
</style>
