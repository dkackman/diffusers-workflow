<script lang="ts">
  // Under the header while the server cannot be reached or wants a token:
  // the one place either is said, so a page's own failure need not repeat it
  import Notice from './Notice.svelte'
  import { NotificationActionButton } from 'carbon-components-svelte'
  import { connection } from '../connection.svelte'
  import { checkNow } from '../statusPoll'

  let { ontoken }: { ontoken: () => void } = $props()
</script>

{#snippet banner(title: string, act: string, onclick: () => void)}
  <Notice kind="warning" role="status" {title}>
    {#snippet actions()}
      <NotificationActionButton {onclick}>{act}</NotificationActionButton>
    {/snippet}
  </Notice>
{/snippet}

{#if connection.state === 'offline'}
  {@render banner(
    "Can't reach the server. Retrying every few seconds.",
    'Retry now',
    () => void checkNow(),
  )}
{:else if connection.state === 'locked'}
  {@render banner('This server needs an API token.', 'Enter token', ontoken)}
{/if}
