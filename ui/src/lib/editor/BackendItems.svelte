<script lang="ts">
  // The attention backends a Select offers: this server's, and the one the
  // document names when the server does not have it
  import { SelectItem } from 'carbon-components-svelte'
  import { attentionBackends } from '../attentionBackends.svelte'

  let { current }: { current: string } = $props()
</script>

{#if current && !attentionBackends.list.includes(current)}
  <SelectItem value={current} text="{current} (not available on this server)" />
{/if}
{#each attentionBackends.list as backend (backend)}
  <SelectItem value={backend} text={backend} />
{/each}
