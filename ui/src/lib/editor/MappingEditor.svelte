<script lang="ts">
  import IconButton from '../ui/IconButton.svelte'
  import SelectField from '../ui/SelectField.svelte'
  import TextField from '../ui/TextField.svelte'
  import Suggest from '../ui/Suggest.svelte'
  import Plus from '@lucide/svelte/icons/plus'
  import Trash2 from '@lucide/svelte/icons/trash-2'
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
        label={key}
        id={`${uid}-${key}`}
        class={isReference(args?.[key]) ? 'mono' : undefined}
        suggestions={valueSuggestions}
        complete={(text) => referenceCompletions(text)}
        title={promptTooltip(args?.[key], promptLibrary.texts)}
        value={displayValue(args?.[key])}
        placeholder={hintFor(key)}
        onchange={(value) => update(key, value)}
      />
      <IconButton
        size="icon"
        icon={Trash2}
        label="remove this argument"
        onclick={() => delete args?.[key]}
      />
    </div>
  {/each}

  <div class="row">
    {#if unusedSuggestions.length}
      <SelectField
        hideLabel
        label="add one of the target's arguments"
        value=""
        title="add one of the target's arguments"
        onchange={(e) => {
          // back to the prompt: each pick adds one
          add(e.currentTarget.value)
          e.currentTarget.value = ''
        }}
      >
        <option value="">add argument…</option>
        {#each unusedSuggestions as suggestion (suggestion.name)}
          <option value={suggestion.name} title={suggestion.hint ?? ''}>
            {suggestion.name}
          </option>
        {/each}
      </SelectField>
    {:else}
      <TextField
        hideLabel
        label="new argument name…"
        placeholder="new argument name…"
        bind:value={newKey}
      />
    {/if}
    <IconButton
      size="icon"
      icon={Plus}
      label="add this argument"
      onclick={() => add(newKey)}
      disabled={unusedSuggestions.length > 0 || !newKey}
    />
  </div>
</div>

<style>
  .mapping {
    display: grid;
    gap: var(--space-4);
  }
  .row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: end;
    gap: var(--space-2);
  }
</style>
