<!-- dw's own disk caches on the server page: the registry's table with a
  clear per cache and, where a cache lists its entries, a delete per entry.
  Read on open, after each clear, and when the models feed moves (a clear
  or an entry delete anywhere) - every read walks the cache's tree, so it
  is never polled. -->
<script lang="ts">
  import * as Table from './kit/table'
  import { Button } from './kit/button'
  import IconButton from './ui/IconButton.svelte'
  import ChevronDown from '@lucide/svelte/icons/chevron-down'
  import ChevronRight from '@lucide/svelte/icons/chevron-right'
  import Trash2 from '@lucide/svelte/icons/trash-2'
  import TriangleAlert from '@lucide/svelte/icons/triangle-alert'
  import { api } from './api'
  import { resource } from './resource.svelte'
  import Panel from './Panel.svelte'
  import LoadState from './ui/LoadState.svelte'
  import DiskMeter from './ui/DiskMeter.svelte'
  import ErrorLine from './ui/ErrorLine.svelte'
  import { action } from './action.svelte'
  import { cacheClearConfirm, cacheEntryConfirm } from './destructive'
  import { formatBytes } from './format'
  import Time from './ui/Time.svelte'
  import type { DiskCacheEntry, DiskCacheInfo } from './types'

  let clearError = $state<unknown>(null)

  const read = resource(() => api.listCaches(), { watch: ['models'] })
  const caches = $derived(read.data?.caches ?? [])
  const refreshCaches = () => read.reload()

  // A refusal (a 409: a job running or queued) carries the server's reason,
  // which ErrorLine shows; the cache list is read again either way
  async function settle(run: () => Promise<unknown>) {
    clearError = null
    try {
      await run()
    } catch (e) {
      clearError = e
    } finally {
      await refreshCaches()
    }
  }

  const clear = action(
    (cache: DiskCacheInfo) => settle(() => api.clearCache(cache.name)),
    {
      doing: (cache) => `clear the ${cache.name} cache`,
      confirm: (cache) => cacheClearConfirm(cache, formatBytes(cache.bytes)),
    },
  )

  // caches whose entry table is expanded, by name
  let expanded = $state<string[]>([])
  const toggle = (name: string) =>
    (expanded = expanded.includes(name)
      ? expanded.filter((n) => n !== name)
      : [...expanded, name])

  const entryLabel = (e: DiskCacheEntry) =>
    e.unreadable ? 'unreadable' : e.component || e.model || e.id.slice(0, 12)

  const entryWhat = (e: DiskCacheEntry) =>
    e.unreadable
      ? `unreadable entry ${e.id.slice(0, 12)}`
      : `${e.component} of ${e.model}`

  const deleteEntry = action(
    (cache: DiskCacheInfo, entry: DiskCacheEntry) =>
      settle(() => api.deleteCacheEntry(cache.name, entry.id)),
    {
      doing: (cache, entry) => `delete ${entryLabel(entry)} from ${cache.name}`,
      confirm: (cache, entry) =>
        cacheEntryConfirm(
          cache.name,
          entryWhat(entry),
          formatBytes(entry.bytes),
          cache.cost_of_clearing,
        ),
    },
  )
  const working = $derived(clear.busy || deleteEntry.busy)
</script>

<Panel title="Caches" class="caches">
  <LoadState of={read} label="the caches" empty={caches.length === 0}>
    {#snippet emptyText()}No disk caches registered.{/snippet}
    {#if clearError}<ErrorLine error={clearError} doing="clear that" />{/if}
    <Table.Root class="cachetable">
      <Table.Header>
        <Table.Row>
          <Table.Head>cache</Table.Head>
          <Table.Head>root</Table.Head>
          <Table.Head>size</Table.Head>
          <Table.Head>files</Table.Head>
          <Table.Head>last used</Table.Head>
          <Table.Head>enabled</Table.Head>
          <Table.Head>disk</Table.Head>
          <Table.Head></Table.Head>
        </Table.Row>
      </Table.Header>
      <Table.Body>
        {#each caches as cache (cache.name)}
          <Table.Row>
            <Table.Cell>{cache.name}</Table.Cell>
            <Table.Cell><code>{cache.root}</code></Table.Cell>
            <Table.Cell>{formatBytes(cache.bytes)}</Table.Cell>
            <Table.Cell>{cache.files}</Table.Cell>
            <Table.Cell class="muted">
              {#if cache.last_used}<Time
                  at={cache.last_used}
                  mode="exact"
                />{:else}—{/if}
            </Table.Cell>
            <Table.Cell>{cache.enabled ? 'yes' : 'no'}</Table.Cell>
            <Table.Cell>
              {#if cache.disk_total && cache.disk_free != null}
                <DiskMeter
                  freeBytes={cache.disk_free}
                  totalBytes={cache.disk_total}
                  title="disk holding the {cache.name} cache"
                />
              {:else}
                <span class="muted">—</span>
              {/if}
            </Table.Cell>
            <Table.Cell>
              <IconButton
                icon={Trash2}
                title={cache.clearable
                  ? `clear the ${cache.name} cache`
                  : (cache.not_clearable_reason ?? 'not clearable')}
                disabled={!cache.clearable || working}
                label="clear the {cache.name} cache"
                onclick={() => clear.run(cache)}
              />
            </Table.Cell>
          </Table.Row>
          {#if cache.enabled && cache.low_disk}
            <Table.Row class="reason">
              <Table.Cell></Table.Cell>
              <Table.Cell colspan={7}>
                <span class="warn lowdisk">
                  <TriangleAlert />volume under the {cache.name} cache's free-space
                  floor - new entries are not saved
                </span>
              </Table.Cell>
            </Table.Row>
          {/if}
          {#if Array.isArray(cache.entries)}
            {const open = $derived(expanded.includes(cache.name))}
            <Table.Row class="reason">
              <Table.Cell></Table.Cell>
              <Table.Cell colspan={7}>
                <Button
                  variant="ghost"
                  size="sm"
                  class="entrytoggle"
                  aria-expanded={open}
                  onclick={() => toggle(cache.name)}
                >
                  {#if open}<ChevronDown />{:else}<ChevronRight />{/if}
                  {cache.entries.length}
                  {cache.entries.length === 1 ? 'entry' : 'entries'}
                </Button>
              </Table.Cell>
            </Table.Row>
            {#if open}
              <Table.Row class="entries">
                <Table.Cell></Table.Cell>
                <Table.Cell colspan={7}>
                  <Table.Root class="entrytable">
                    <Table.Header>
                      <Table.Row>
                        <Table.Head>component</Table.Head>
                        <Table.Head>model</Table.Head>
                        <Table.Head>subfolder</Table.Head>
                        <Table.Head>size</Table.Head>
                        <Table.Head>created</Table.Head>
                        <Table.Head>last hit</Table.Head>
                        <Table.Head>id</Table.Head>
                        <Table.Head></Table.Head>
                      </Table.Row>
                    </Table.Header>
                    <Table.Body>
                      {#each cache.entries as entry (entry.id)}
                        <Table.Row>
                          <Table.Cell class={{ muted: entry.unreadable }}>
                            {entry.unreadable ? 'unreadable' : entry.component}
                          </Table.Cell>
                          <Table.Cell>{entry.model || '—'}</Table.Cell>
                          <Table.Cell>{entry.subfolder || '—'}</Table.Cell>
                          <Table.Cell>{formatBytes(entry.bytes)}</Table.Cell>
                          <Table.Cell class="muted">
                            {#if entry.created}<Time
                                at={entry.created}
                                mode="exact"
                              />{:else}—{/if}
                          </Table.Cell>
                          <Table.Cell class="muted">
                            {#if entry.last_hit != null}<Time
                                at={entry.last_hit}
                                mode="exact"
                              />{:else}—{/if}
                          </Table.Cell>
                          <Table.Cell>
                            <code title={entry.id}>
                              {entry.id.slice(0, 12)}
                            </code>
                          </Table.Cell>
                          <Table.Cell>
                            <IconButton
                              icon={Trash2}
                              title={cache.clearable
                                ? `delete ${entryLabel(entry)} from the ${cache.name} cache`
                                : (cache.not_clearable_reason ??
                                  'not clearable')}
                              disabled={!cache.clearable || working}
                              label="delete {entryLabel(
                                entry,
                              )} from the {cache.name} cache"
                              onclick={() => deleteEntry.run(cache, entry)}
                            />
                          </Table.Cell>
                        </Table.Row>
                      {/each}
                    </Table.Body>
                  </Table.Root>
                </Table.Cell>
              </Table.Row>
            {/if}
          {/if}
          {#if !cache.clearable && cache.not_clearable_reason}
            <Table.Row class="reason">
              <Table.Cell></Table.Cell>
              <Table.Cell colspan={7} class="muted">
                {cache.not_clearable_reason}
              </Table.Cell>
            </Table.Row>
          {/if}
        {/each}
      </Table.Body>
    </Table.Root>
  </LoadState>
</Panel>

<style>
  /* A path in a narrow column breaks letter by letter: past this the table
     scrolls inside its own frame */
  :global(.cachetable),
  :global(.entrytable) {
    min-width: 66rem;
  }
  .lowdisk {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
</style>
