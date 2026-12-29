<script lang="ts">
  // The attention backends a Select offers: this server's, and the one the
  // document names when the server does not have it
  import { attentionBackends } from '../attentionBackends.svelte'

  let { current }: { current: string } = $props()
</script>

{#if current && !attentionBackends.list.includes(current)}
  <option value={current}>{current} (not available on this server)</option>
{/if}
{#each attentionBackends.list as backend (backend)}
  <option value={backend}>{backend}</option>
{/each}
