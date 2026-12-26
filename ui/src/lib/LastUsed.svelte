<script lang="ts">
  // When the open workspace was last used, at the top of each of its pages:
  // the newest of its saved workflows and assets, its runs and its requests
  // ledger, as the server measures it (`times=true`)
  import Time from './ui/Time.svelte'
  import { formatExact } from './format'
  import { resource } from './resource.svelte'
  import { relistWorkspaces, workspace } from './workspace.svelte'

  let { name }: { name: string } = $props()

  // The time moves with the work, and the sidebar relists only when a
  // workspace itself changes. Lazy: the shell has read the listing already
  resource(() => relistWorkspaces(), {
    watch: ['workflows', 'jobs', 'gallery', 'assets', 'requests'],
    lazy: true,
  })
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
    font-size: var(--t-xs);
    white-space: nowrap;
  }
  /* a phone's top bar has no room beside the breadcrumb */
  @media (max-width: 640px) {
    .lastused {
      display: none;
    }
  }
</style>
