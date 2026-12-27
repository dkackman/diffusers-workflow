<script lang="ts">
  import { Button } from '../kit/button'
  import CheckField from '../ui/CheckField.svelte'
  import Plus from '@lucide/svelte/icons/plus'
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
      variant="ghost"
      size="sm"
      aria-label="Add a model to {tier}"
      aria-haspopup="dialog"
      aria-expanded={open}
      onclick={() => (open = !open)}
    >
      <Plus />
      add
    </Button>
  {/snippet}
  <form onsubmit={add}>
    <div class="grid gap-4">
      <Suggest
        label="Workflow"
        aria-label="workflow to add to {tier}"
        placeholder="a workflow…"
        suggestions={catalog}
        bind:value={name}
      />
      <fieldset class="grid gap-1.5">
        <legend class="hint mb-1.5">
          Only on these devices — leave empty for any
        </legend>
        <div class="flex gap-4">
          {#each DEVICES as device (device)}
            <CheckField
              label={device}
              bind:checked={
                () => devices.includes(device),
                (on) =>
                  (devices = on
                    ? [...devices, device]
                    : devices.filter((d) => d !== device))
              }
            />
          {/each}
        </div>
      </fieldset>
      <Button type="submit" size="sm" disabled={!name.trim()}>Add</Button>
    </div>
  </form>
</Popover>
