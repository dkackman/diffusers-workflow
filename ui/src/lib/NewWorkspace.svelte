<script lang="ts">
  // The sidebar's new-workspace form. It opens with focus in the field and
  // closes on Escape, Cancel, success (which lands on the new overview) or a
  // focus that leaves it while the field is empty: a typed name stays until
  // Cancel or Escape (and the parent holds it, so a collapse keeps it). A refused name is said beside the field, the draft
  // kept and focus back in it; Enter twice creates it once
  import { onMount } from 'svelte'
  import { Button, TextInput } from 'carbon-components-svelte'
  import { createWorkspaceAndGo } from './workspaceActions'
  import { action } from './action.svelte'

  let {
    onclose,
    name = $bindable(''),
  }: { onclose?: () => void; name?: string } = $props()

  let error = $state('')
  let form = $state<HTMLFormElement | null>(null)
  let input = $state<HTMLInputElement | null>(null)

  onMount(() => input?.focus())

  const creating = action(
    async (wanted: string) => {
      const failure = await createWorkspaceAndGo(wanted)
      if (failure) {
        error = failure
        input?.focus()
      } else onclose?.()
      return failure
    },
    { doing: (wanted) => `create workspace ${wanted}` },
  )
  const submit = () => void creating.run(name.trim())

  function onkeydown(e: KeyboardEvent) {
    if (e.key === 'Escape') {
      // the form's, not the nav's around it
      e.stopPropagation()
      onclose?.()
    } else if (e.key === 'Enter' && e.target === input) {
      e.preventDefault()
      submit()
    }
  }
  function onfocusout(e: FocusEvent) {
    const to = e.relatedTarget as Node | null
    if (!form?.contains(to) && !name.trim()) onclose?.()
  }
</script>

<form
  class="newws"
  bind:this={form}
  aria-busy={creating.busy}
  onsubmit={(e) => {
    e.preventDefault()
    submit()
  }}
  {onfocusout}
>
  <TextInput
    size="sm"
    bind:ref={input}
    bind:value={name}
    labelText="new workspace name"
    hideLabel
    placeholder="name"
    invalid={!!error}
    invalidText={error}
    {onkeydown}
  />
  <div class="buttons">
    <Button type="submit" size="small" {onkeydown}>Create</Button>
    <Button size="small" kind="ghost" onclick={() => onclose?.()} {onkeydown}>
      Cancel
    </Button>
  </div>
</form>

<style>
  .newws {
    padding: var(--cds-spacing-03) var(--cds-spacing-05);
  }
  .buttons {
    display: flex;
    margin-top: var(--cds-spacing-03);
  }
</style>
