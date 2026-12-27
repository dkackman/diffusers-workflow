<script lang="ts">
  import { InlineNotification } from 'carbon-components-svelte'
  import type { Snippet } from 'svelte'
  import { storageGet, storageSet } from './storage'

  let { storageKey, children }: { storageKey: string; children: Snippet } =
    $props()

  // The legacy pages stored the string '1' - any truthy stored value
  // counts as dismissed
  // svelte-ignore state_referenced_locally
  let show = $state(!storageGet(storageKey, false))

  function dismiss() {
    show = false
    storageSet(storageKey, true)
  }
</script>

{#if show}
  <InlineNotification
    kind="info"
    lowContrast
    fullWidth
    closeButtonDescription="dismiss this hint"
    on:close={dismiss}
  >
    {#snippet subtitleChildren()}{@render children()}{/snippet}
  </InlineNotification>
{/if}
