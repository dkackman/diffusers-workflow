<script lang="ts">
  import {
    Button,
    Select,
    SelectItem,
    TextInput,
  } from 'carbon-components-svelte'
  import Suggest from '../ui/Suggest.svelte'
  import Add from 'carbon-icons-svelte/lib/Add.svelte'
  import TrashCan from 'carbon-icons-svelte/lib/TrashCan.svelte'
  import { displayValue, isReference } from '../editor'
  import { commitArgument } from './commit'
  import { promptLibrary } from '../promptlib.svelte'
  import { promptTooltip } from '../prompts'
  import { referenceCompletions } from '../refcomplete.svelte'
  import type { StepArguments } from '../types'

  let {
    args = $bindable(),
    suggestions = [],
    valueSuggestions = [],
  }: {
    args?: StepArguments
    suggestions?: Array<{ name: string; hint?: string }>
    /** What a value may be: the references the step can make */
    valueSuggestions?: readonly string[]
  } = $props()

  const uid = $props.id()
  let newKey = $state('')

  const unusedSuggestions = $derived(
    suggestions.filter((s) => !(s.name in (args ?? {}))),
  )
  const hintFor = (key: string) =>
    suggestions.find((s) => s.name === key)?.hint ?? ''

  function update(key: string, raw: string) {
    if (args) args[key] = commitArgument(undefined, raw, args[key], key)
  }

  function add(key: string) {
    if (!key || key in (args ?? {})) return
    if (args) args[key] = ''
    else args = { [key]: '' }
    newKey = ''
  }
</script>

<div class="mapping">
  {#each Object.keys(args ?? {}) as key (key)}
    <div class="row">
      <Suggest
        labelText={key}
        id={`${uid}-${key}`}
        class={isReference(args?.[key]) ? 'mono' : undefined}
        suggestions={valueSuggestions}
        complete={(text) => referenceCompletions(text)}
        title={promptTooltip(args?.[key], promptLibrary.texts)}
        value={displayValue(args?.[key])}
        placeholder={hintFor(key)}
        onchange={(value) => update(key, value)}
      />
      <Button
        kind="ghost"
        size="field"
        icon={TrashCan}
        iconDescription="remove this argument"
        onclick={() => delete args?.[key]}
      />
    </div>
  {/each}

  <div class="row">
    {#if unusedSuggestions.length}
      <Select
        hideLabel
        labelText="add one of the target's arguments"
        selected=""
        title="add one of the target's arguments"
        onchangecapture={(e) => {
          // emptied on the way down, so Carbon reads it empty too
          add(e.currentTarget.value)
          e.currentTarget.value = ''
        }}
      >
        <SelectItem value="" text="add argument…" />
        {#each unusedSuggestions as suggestion (suggestion.name)}
          <SelectItem
            value={suggestion.name}
            title={suggestion.hint ?? ''}
            text={suggestion.name}
          />
        {/each}
      </Select>
    {:else}
      <TextInput
        hideLabel
        labelText="new argument name…"
        placeholder="new argument name…"
        bind:value={newKey}
      />
    {/if}
    <Button
      kind="ghost"
      size="field"
      icon={Add}
      iconDescription="add this argument"
      onclick={() => add(newKey)}
      disabled={unusedSuggestions.length > 0 || !newKey}
    />
  </div>
</div>

<style>
  .mapping {
    display: grid;
    gap: var(--cds-spacing-05);
  }
  .row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: end;
    gap: var(--cds-spacing-03);
  }
</style>
