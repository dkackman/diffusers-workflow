<script lang="ts">
  import IconButton from '../ui/IconButton.svelte'
  import TextField from '../ui/TextField.svelte'
  import Plus from '@lucide/svelte/icons/plus'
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
  <TextField
    hideLabel
    label="new variable name…"
    placeholder="new variable name…"
    bind:value={name}
    oninput={() => (problem = null)}
    onkeydown={(e) => e.key === 'Enter' && !e.isComposing && add()}
    error={problem}
  />
  <IconButton
    size="icon"
    icon={Plus}
    label="add this variable to the workflow"
    onclick={add}
    disabled={!name}
  />
</div>

<style>
  .add {
    display: flex;
    gap: var(--space-2);
  }
</style>
