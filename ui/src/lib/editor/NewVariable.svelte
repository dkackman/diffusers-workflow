<script lang="ts">
  import { Button, TextInput } from 'carbon-components-svelte'
  import Add from 'carbon-icons-svelte/lib/Add.svelte'
  import { variableNameProblem } from './variableTypes'

  let {
    taken,
    onadd,
  }: {
    taken: string[]
    /** Called with a name the engine accepts and no variable has yet */
    onadd: (name: string) => void
  } = $props()

  let name = $state('')
  let problem = $state<string | null>(null)

  function add() {
    if (!name) return
    problem = variableNameProblem(name, taken)
    if (problem) return
    onadd(name)
    name = ''
  }
</script>

<div class="add">
  <TextInput
    hideLabel
    labelText="new variable name…"
    placeholder="new variable name…"
    bind:value={name}
    oninput={() => (problem = null)}
    onkeydown={(e) => e.key === 'Enter' && !e.isComposing && add()}
    invalid={!!problem}
    invalidText={problem ?? ''}
  />
  <Button
    kind="ghost"
    size="field"
    icon={Add}
    iconDescription="add this variable to the workflow"
    onclick={add}
    disabled={!name}
  />
</div>

<style>
  .add {
    display: flex;
    gap: var(--cds-spacing-03);
  }
</style>
