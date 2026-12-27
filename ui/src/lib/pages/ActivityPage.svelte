<script lang="ts">
  import Box from '../ui/Box.svelte'
  import { api } from '../api'
  import ActiveDownloads from '../ActiveDownloads.svelte'
  import JobsPage from './JobsPage.svelte'
  import ServerHealthList from '../ServerHealthList.svelte'
  import LoadState from '../ui/LoadState.svelte'
  import { resource } from '../resource.svelte'
  import { serverHref } from '../routes'
  import PageHeader from '../ui/PageHeader.svelte'

  // Static while the server runs; a reconnect or an accepted token raises
  // the epoch, which reads it again, so the page recovers on its own
  const read = resource(() => api.server(), { watch: [] })
  const info = $derived(read.data ?? null)

  // An update started or finished elsewhere moves models; a running one is
  // polled so this line goes when it finishes. SoftwareVersions on the
  // System page shows the update itself
  const diffusersRead = resource(() => api.diffusersStatus(), {
    watch: ['models'],
    alsoLive: (): number | null => (updating ? 2000 : null),
  })
  const dwRead = resource(() => api.dwStatus(), {
    watch: ['models'],
    alsoLive: (): number | null => (updating ? 2000 : null),
  })
  const updating = $derived(
    diffusersRead.data?.status === 'running' ||
      dwRead.data?.status === 'running',
  )
</script>

<!-- What this server is doing: the queue across every workspace lives here
     because the queue is the server's, not any one workspace's -->
<PageHeader
  title="Activity"
  secondary={info
    ? `${info.hostname} · v${info.version} · ${info.device}`
    : undefined}
/>

<!-- No skeleton: each read fills a line, and only its failure is news -->
{#snippet pending()}{/snippet}
<LoadState of={read} label="the server's details" skeleton={pending} />
<LoadState of={diffusersRead} label="diffusers status" skeleton={pending} />
<LoadState of={dwRead} label="dw status" skeleton={pending} />

<Box>
  <ServerHealthList />
</Box>

<ActiveDownloads />

{#if updating}
  <p class="muted updating">
    <a class="link" href={serverHref('system')}>dw / diffusers updating…</a>
  </p>
{/if}

<div class="alljobs">
  <JobsPage scope="all" />
</div>

<style>
  .updating {
    margin: 0 0 var(--space-3);
    font-size: 0.9rem;
  }
  .alljobs {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: var(--space-4);
    margin-top: var(--space-5);
    padding-top: var(--space-5);
    border-top: 1px solid var(--border);
  }
</style>
