<script lang="ts">
  import {
    Button,
    Checkbox,
    CheckboxGroup,
    Stack,
  } from 'carbon-components-svelte'
  import Add from 'carbon-icons-svelte/lib/Add.svelte'
  import Popover from '../ui/Popover.svelte'
  import Suggest from '../ui/Suggest.svelte'
  import { DEVICES } from './ladderDraft'

  // The `+ add` at the end of a tier's chain (#1762): a popover with the
  // workflow picker over the catalog and an optional "only on" device
  // choice. What is picked is the caller's to append
  let {
    tier,
    catalog,
    onadd,
  }: {
    tier: string
    /** The workflow names a target may name */
    catalog: readonly string[]
    onadd: (name: string, devices: string[]) => void
  } = $props()

  let open = $state(false)
  let name = $state('')
  let devices = $state<string[]>([])

  // each opening starts blank
  $effect(() => {
    if (!open) {
      name = ''
      devices = []
    }
  })

  function add(event: SubmitEvent) {
    event.preventDefault()
    if (!name.trim()) return
    onadd(name.trim(), [...devices])
    open = false
  }
</script>

<Popover bind:open label="Add a model to {tier}">
  {#snippet trigger()}
    <Button
      kind="ghost"
      size="small"
      icon={Add}
      aria-label="Add a model to {tier}"
      aria-haspopup="dialog"
      aria-expanded={open}
      onclick={() => (open = !open)}
    >
      add
    </Button>
  {/snippet}
  <form onsubmit={add}>
    <Stack gap={5}>
      <Suggest
        labelText="Workflow"
        aria-label="workflow to add to {tier}"
        placeholder="a workflow…"
        suggestions={catalog}
        bind:value={name}
      />
      <CheckboxGroup
        bind:selected={devices}
        legendText="Only on these devices — leave empty for any"
      >
        {#each DEVICES as device (device)}
          <Checkbox value={device} labelText={device} />
        {/each}
      </CheckboxGroup>
      <Button type="submit" size="small" disabled={!name.trim()}>Add</Button>
    </Stack>
  </form>
</Popover>
