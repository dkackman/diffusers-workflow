<!-- dw's own disk caches on the server page: the registry's table with a
  clear per cache and, where a cache lists its entries, a delete per entry.
  Read on open, after each clear, and when the models feed moves (a clear
  or an entry delete anywhere) - every read walks the cache's tree, so it
  is never polled. -->
<script lang="ts">
  import {
    Button,
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow,
  } from 'carbon-components-svelte'
  import ChevronDown from 'carbon-icons-svelte/lib/ChevronDown.svelte'
  import ChevronRight from 'carbon-icons-svelte/lib/ChevronRight.svelte'
  import TrashCan from 'carbon-icons-svelte/lib/TrashCan.svelte'
  import WarningAlt from 'carbon-icons-svelte/lib/WarningAlt.svelte'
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
    <Table size="short" class="cachetable">
      <TableHead>
        <TableRow>
          <TableHeader>cache</TableHeader>
          <TableHeader>root</TableHeader>
          <TableHeader>size</TableHeader>
          <TableHeader>files</TableHeader>
          <TableHeader>last used</TableHeader>
          <TableHeader>enabled</TableHeader>
          <TableHeader>disk</TableHeader>
          <TableHeader></TableHeader>
        </TableRow>
      </TableHead>
      <TableBody>
        {#each caches as cache (cache.name)}
          <TableRow>
            <TableCell>{cache.name}</TableCell>
            <TableCell><code>{cache.root}</code></TableCell>
            <TableCell>{formatBytes(cache.bytes)}</TableCell>
            <TableCell>{cache.files}</TableCell>
            <TableCell class="muted">
              {#if cache.last_used}<Time
                  at={cache.last_used}
                  mode="exact"
                />{:else}—{/if}
            </TableCell>
            <TableCell>{cache.enabled ? 'yes' : 'no'}</TableCell>
            <TableCell>
              {#if cache.disk_total && cache.disk_free != null}
                <DiskMeter
                  freeBytes={cache.disk_free}
                  totalBytes={cache.disk_total}
                  title="disk holding the {cache.name} cache"
                />
              {:else}
                <span class="muted">—</span>
              {/if}
            </TableCell>
            <TableCell>
              <Button
                kind="ghost"
                size="small"
                icon={TrashCan}
                iconDescription={cache.clearable
                  ? `clear the ${cache.name} cache`
                  : (cache.not_clearable_reason ?? 'not clearable')}
                disabled={!cache.clearable || working}
                aria-label="clear the {cache.name} cache"
                onclick={() => clear.run(cache)}
              />
            </TableCell>
          </TableRow>
          {#if cache.enabled && cache.low_disk}
            <TableRow class="reason">
              <TableCell></TableCell>
              <TableCell colspan={7}>
                <span class="warn lowdisk">
                  <WarningAlt />volume under the {cache.name} cache's free-space floor
                  - new entries are not saved
                </span>
              </TableCell>
            </TableRow>
          {/if}
          {#if Array.isArray(cache.entries)}
            {const open = $derived(expanded.includes(cache.name))}
            <TableRow class="reason">
              <TableCell></TableCell>
              <TableCell colspan={7}>
                <Button
                  kind="ghost"
                  size="small"
                  icon={open ? ChevronDown : ChevronRight}
                  class="entrytoggle"
                  aria-expanded={open}
                  onclick={() => toggle(cache.name)}
                >
                  {cache.entries.length}
                  {cache.entries.length === 1 ? 'entry' : 'entries'}
                </Button>
              </TableCell>
            </TableRow>
            {#if open}
              <TableRow class="entries">
                <TableCell></TableCell>
                <TableCell colspan={7}>
                  <Table size="short" class="entrytable">
                    <TableHead>
                      <TableRow>
                        <TableHeader>component</TableHeader>
                        <TableHeader>model</TableHeader>
                        <TableHeader>subfolder</TableHeader>
                        <TableHeader>size</TableHeader>
                        <TableHeader>created</TableHeader>
                        <TableHeader>last hit</TableHeader>
                        <TableHeader>id</TableHeader>
                        <TableHeader></TableHeader>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {#each cache.entries as entry (entry.id)}
                        <TableRow>
                          <TableCell class={{ muted: entry.unreadable }}>
                            {entry.unreadable ? 'unreadable' : entry.component}
                          </TableCell>
                          <TableCell>{entry.model || '—'}</TableCell>
                          <TableCell>{entry.subfolder || '—'}</TableCell>
                          <TableCell>{formatBytes(entry.bytes)}</TableCell>
                          <TableCell class="muted">
                            {#if entry.created}<Time
                                at={entry.created}
                                mode="exact"
                              />{:else}—{/if}
                          </TableCell>
                          <TableCell class="muted">
                            {#if entry.last_hit != null}<Time
                                at={entry.last_hit}
                                mode="exact"
                              />{:else}—{/if}
                          </TableCell>
                          <TableCell>
                            <code title={entry.id}>
                              {entry.id.slice(0, 12)}
                            </code>
                          </TableCell>
                          <TableCell>
                            <Button
                              kind="ghost"
                              size="small"
                              icon={TrashCan}
                              iconDescription={cache.clearable
                                ? `delete ${entryLabel(entry)} from the ${cache.name} cache`
                                : (cache.not_clearable_reason ??
                                  'not clearable')}
                              disabled={!cache.clearable || working}
                              aria-label="delete {entryLabel(
                                entry,
                              )} from the {cache.name} cache"
                              onclick={() => deleteEntry.run(cache, entry)}
                            />
                          </TableCell>
                        </TableRow>
                      {/each}
                    </TableBody>
                  </Table>
                </TableCell>
              </TableRow>
            {/if}
          {/if}
          {#if !cache.clearable && cache.not_clearable_reason}
            <TableRow class="reason">
              <TableCell></TableCell>
              <TableCell colspan={7} class="muted">
                {cache.not_clearable_reason}
              </TableCell>
            </TableRow>
          {/if}
        {/each}
      </TableBody>
    </Table>
  </LoadState>
</Panel>

<style>
  /* A path in a narrow column breaks letter by letter: past this the table
     scrolls inside its own frame, as Carbon has it */
  :global(.cachetable),
  :global(.entrytable) {
    min-width: 66rem;
  }
  .lowdisk {
    display: flex;
    align-items: center;
    gap: var(--cds-spacing-03);
  }
</style>
