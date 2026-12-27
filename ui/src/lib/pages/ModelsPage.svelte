<script lang="ts">
  import { api } from '../api'
  import { resource } from '../resource.svelte'
  import { serverHref, type ModelsTab } from '../routes'
  import { gbFromBytes as gb } from '../format'
  import DiskMeter from '../ui/DiskMeter.svelte'
  import PageHeader from '../ui/PageHeader.svelte'
  import ModelsDownloaded from './ModelsDownloaded.svelte'
  import PreferencesPage from './PreferencesPage.svelte'

  let { tab }: { tab: ModelsTab } = $props()

  // The hub cache follows the models feed (a delete or a download, here or
  // by an agent); the header, the tab count and the Downloaded table all show
  // this one read
  const cacheRead = resource(() => api.listModels(), { watch: ['models'] })
  const cache = $derived(cacheRead.data ?? null)
</script>

<PageHeader title="Models">
  {#if cache}
    <span class="muted" title={cache.cache_dir}>
      {cache.repos.length} cached · {gb(cache.size_on_disk)} GB
    </span>
  {/if}
  {#snippet actions()}
    {#if cache && cache.disk_total && cache.disk_free != null}
      <DiskMeter
        freeBytes={cache.disk_free}
        totalBytes={cache.disk_total}
        title="disk holding the hub cache"
        icon
      />
    {/if}
  {/snippet}
</PageHeader>

<!-- Links, not kit Tabs: each is a page with its own address, and the route
     alone says which is current - a leave guard can refuse the way out -->
<nav
  aria-label="Models"
  class="bg-muted inline-flex w-fit items-center gap-0.5 rounded-lg p-0.5"
>
  {@render go('preferences', 'Preferences')}
  {@render go(
    'downloaded',
    `Downloaded${cache ? ` · ${cache.repos.length}` : ''}`,
  )}
</nav>

{#snippet go(to: ModelsTab, label: string)}
  <a
    href={serverHref('models', to)}
    aria-current={tab === to ? 'page' : undefined}
    class={[
      'rounded-md px-3 py-1 font-medium',
      tab === to
        ? 'bg-background text-foreground shadow-sm dark:bg-input/50'
        : 'text-muted-foreground hover:text-foreground',
    ]}
  >
    {label}
  </a>
{/snippet}

{#if tab === 'downloaded'}
  <ModelsDownloaded {cacheRead} />
{:else}
  <PreferencesPage />
{/if}
