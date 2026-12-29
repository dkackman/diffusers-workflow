<script lang="ts">
  import { Button } from '../kit/button'
  import Box from '../ui/Box.svelte'
  import TextField from '../ui/TextField.svelte'
  import { tick } from 'svelte'
  import { ApiError } from '../api'
  import { action } from '../action.svelte'
  import { notify } from '../toast'
  import type { LedgerRequest } from '../types'
  import type { PlanStore } from './planStore.svelte'

  // The agent's proposal to close the request (ledger.py `close_proposal`):
  // only the user closes one, so a pending proposal waits here for Close,
  // which writes the proposed state as the menu's Mark done does (and
  // settles the proposal as accepted), or Keep open, which declines it
  // with an optional one-line note the agent reads through get_request.
  // A declined proposal stays as a quiet line until the next one.
  let {
    request,
    store,
    onclose,
    closing = false,
  }: {
    request: LedgerRequest
    store: PlanStore
    /** Write the proposed state: the menu's state write, its 409 message
     * and its Undo */
    onclose: (state: LedgerRequest['state']) => void
    /** That write is in flight */
    closing?: boolean
  } = $props()

  /** The server takes one line of at most 200 characters */
  const NOTE_MAX = 200

  const proposal = $derived(
    request.state === 'open' ? (request.close_proposal ?? null) : null,
  )
  const pending = $derived(proposal?.outcome === 'pending' ? proposal : null)
  const declined = $derived(proposal?.outcome === 'declined' ? proposal : null)
  const what = $derived(
    pending?.state === 'abandoned' ? 'abandon this' : 'mark this done',
  )

  let asking = $state(false)
  let note = $state('')
  let field = $state<HTMLInputElement | null>(null)

  async function ask() {
    asking = true
    await tick()
    field?.focus()
  }
  function cancel() {
    asking = false
    note = ''
  }

  /** The decline, through the store as every edit is: over the proposal
   * this page showed, so one the agent replaced since is never answered */
  const declining = action(
    async (revision: number) => {
      const text = note.trim()
      try {
        const outcome = await store.push({
          kind: 'decline',
          revision,
          ...(text ? { note: text } : {}),
        })
        if (outcome.status === 'saved') cancel()
      } catch (error) {
        if (error instanceof ApiError && error.code === 'stale_revision') {
          notify.error(
            'The plan changed since this page read it. Look again, then try that.',
          )
          return
        }
        throw error
      }
    },
    { doing: 'keep it open' },
  )
  const decline = () => {
    if (pending) void declining.run(pending.revision)
  }

  function onkeydown(event: KeyboardEvent) {
    if (event.key === 'Escape') {
      event.preventDefault()
      cancel()
    }
  }
</script>

{#if pending}
  <Box
    role="region"
    aria-label="The agent's proposal to close this request"
    data-testid="close-proposal"
  >
    <p class="said">
      The agent proposes to {what}: <span class="reason">{pending.reason}</span>
    </p>
    {#if asking}
      <form
        class="answer"
        onsubmit={(event) => {
          event.preventDefault()
          decline()
        }}
      >
        <TextField
          hideLabel
          label="Why it stays open, for the agent (optional)"
          bind:ref={field}
          bind:value={note}
          {onkeydown}
          maxlength={NOTE_MAX}
          placeholder="Why it stays open (optional)"
        />
        <Button size="sm" type="submit" disabled={declining.busy}>
          Keep open
        </Button>
        <Button
          variant="outline"
          size="sm"
          disabled={declining.busy}
          onclick={cancel}
        >
          Cancel
        </Button>
      </form>
    {:else}
      <div class="answer">
        <Button
          size="sm"
          disabled={closing}
          onclick={() => onclose(pending.state)}
        >
          Close
        </Button>
        <Button variant="outline" size="sm" onclick={ask}>Keep open</Button>
      </div>
    {/if}
  </Box>
{:else if declined}
  <p class="muted kept" data-testid="close-declined">
    {declined.note
      ? `You kept this open: ${declined.note}`
      : 'You kept this open.'}
  </p>
{/if}

<style>
  .said {
    margin: 0 0 var(--space-3);
    min-width: 0;
    overflow-wrap: anywhere;
  }
  .reason {
    font-weight: 600;
  }
  .answer {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
  }

  .kept {
    margin: 0;
    overflow-wrap: anywhere;
  }
</style>
