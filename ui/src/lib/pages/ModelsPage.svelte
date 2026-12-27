<script lang="ts">
  import { Tab, Tabs } from 'carbon-components-svelte'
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

<!-- The route alone says which is current: a leave guard can refuse the way
     out, so Carbon is kept from marking a tab at the click itself -->
<Tabs
  navigation
  aria-label="Models"
  selected={tab === 'preferences' ? 0 : 1}
  onclickcapture={(e: MouseEvent) => e.stopPropagation()}
>
  <Tab href={serverHref('models', 'preferences')} label="Preferences" />
  <Tab
    href={serverHref('models', 'downloaded')}
    label={`Downloaded${cache ? ` · ${cache.repos.length}` : ''}`}
  />
</Tabs>

{#if tab === 'downloaded'}
  <ModelsDownloaded {cacheRead} />
{:else}
  <PreferencesPage />
{/if}
