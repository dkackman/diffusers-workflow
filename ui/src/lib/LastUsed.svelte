<script lang="ts">
  // When the open workspace was last used, at the top of each of its pages:
  // the newest of its saved workflows and assets, its runs and its requests
  // ledger, as the server measures it (`times=true`). The Sidebar's listing
  // keeps it fresh
  import Time from './ui/Time.svelte'
  import { formatExact } from './format'
  import { workspace } from './workspace.svelte'

  let { name }: { name: string } = $props()
  const at = $derived(workspace.changed[name])
</script>

{#if at}
  <span class="muted lastused">
    <Time
      {at}
      label="last used"
      title={`${formatExact(at)} - the last job, or change to a workflow, asset or request, in ${name}`}
    />
  </span>
{/if}

<style>
  .lastused {
    font-size: var(--cds-label-01-font-size);
    white-space: nowrap;
  }
  /* a phone's top bar has no room beside the breadcrumb */
  @media (max-width: 640px) {
    .lastused {
      display: none;
    }
  }
</style>
