<script lang="ts">
  import { untrack, type Snippet } from 'svelte'
  import { Button } from './kit/button'
  import TextField from './ui/TextField.svelte'
  import { getApiToken, setApiToken } from './token'
  import { api } from './api'
  import { describeError } from './apiErrors'
  import { notify } from './toast'
  import Popover from './ui/Popover.svelte'

  let {
    open = $bindable(false),
    trigger,
  }: { open?: boolean; trigger: Snippet } = $props()

  let value = $state(getApiToken())
  let refused = $state<string | null>(null)
  let checking = $state(false)

  // Each opening starts from the stored token, with no earlier refusal
  $effect(() => {
    if (open)
      untrack(() => {
        refused = null
        value = getApiToken()
      })
  })

  // The token is asked about as it is saved: an accepted one ends a lock at
  // once (send() reports the answer, which raises the connection epoch)
  async function save() {
    setApiToken(value)
    value = getApiToken()
    refused = null
    checking = true
    try {
      await api.checkToken()
      open = false
      notify.success('Token accepted')
    } catch (e) {
      const described = describeError(e)
      refused =
        described.kind === 'locked'
          ? 'The server refused that token'
          : described.title
    } finally {
      checking = false
    }
  }
</script>

<Popover bind:open label="API token" {trigger} align="end">
  <TextField
    type="password"
    label="API token"
    hint="Only needed if the server was started with --token or DW_API_TOKEN. Stored in this browser's local storage."
    bind:value
    error={refused}
    onkeydown={(e) => e.key === 'Enter' && !checking && void save()}
  />
  <Button size="sm" class="self-start" onclick={save} disabled={checking}>
    Save
  </Button>
</Popover>
