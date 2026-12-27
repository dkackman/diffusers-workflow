<script lang="ts">
  import Notice from '../ui/Notice.svelte'
  import { NotificationActionButton } from 'carbon-components-svelte'
  import type { LedgerHistoryEntry } from '../types'
  import {
    ANSWERS,
    appliedText,
    changedText,
    goneText,
    type Conflict,
  } from './conflict'

  // What the page says when the plan moved under an edit. Three cases:
  // the edit went on top of the other write (`applied`, a status line);
  // the item changed, so the edit was held back and the user is asked
  // (`changed`); the edit no longer applies (`gone`). The last two are
  // alerts: something the user did was not done
  let {
    applied,
    conflict,
    onagain,
    ondismiss,
    onsee,
  }: {
    /** The write the user's change went on top of; null when the history
     * no longer holds it. Leave out for a conflict card */
    applied?: LedgerHistoryEntry | null
    conflict?: Conflict
    /** Make the held-back edit anyway; left out while the request is
     * closed, where the write must not be offered */
    onagain?: () => void
    ondismiss: () => void
    /** Show that write among the plan's changes */
    onsee?: (revision: number) => void
  } = $props()

  const answers = $derived(conflict ? ANSWERS[conflict.intent.kind] : undefined)
</script>

{#if conflict}
  <Notice
    kind="warning"
    role="alert"
    title={conflict.kind === 'changed'
      ? changedText(conflict)
      : goneText(conflict)}
  >
    {#snippet actions()}
      {#if conflict.kind === 'changed'}
        {#if onagain}
          <NotificationActionButton onclick={onagain}>
            {answers?.[0] ?? 'Do it anyway'}
          </NotificationActionButton>
        {/if}
        <NotificationActionButton onclick={ondismiss}>
          {answers?.[1] ?? 'Leave it'}
        </NotificationActionButton>
      {:else}
        <NotificationActionButton onclick={ondismiss}>
          Dismiss
        </NotificationActionButton>
      {/if}
    {/snippet}
  </Notice>
{:else}
  <Notice
    kind="info"
    role="status"
    title={appliedText(applied ?? null)}
    closeButtonDescription="Dismiss"
    onclose={ondismiss}
  >
    {#snippet actions()}
      {#if applied && onsee}
        <NotificationActionButton onclick={() => onsee(applied.revision)}>
          See changes
        </NotificationActionButton>
      {/if}
    {/snippet}
  </Notice>
{/if}
