<script lang="ts">
  import { Button, ProgressBar } from 'carbon-components-svelte'
  import Close from 'carbon-icons-svelte/lib/Close.svelte'
  import { api } from './api'
  import { action } from './action.svelte'
  import { downloadLabel } from './downloadLabel'
  import { gbFromBytes as gb } from './format'
  import { resource } from './resource.svelte'
  import LoadState from './ui/LoadState.svelte'
  import type { ModelDownload } from './types'

  // `onfinished`: called when a download that was running is no longer, so a
  // page listing what the downloads wrote can read it again
  let { onfinished }: { onfinished?: () => void } = $props()

  // Downloads follow the models feed (one started or cancelled, here or by
  // an agent); one in flight also keeps a 2 s poll while it runs
  const downloadsRead = resource(() => api.listDownloads(), {
    watch: ['models'],
    alsoLive: (): number | null => (active ? 2000 : null),
  })
  const downloads = $derived(downloadsRead.data?.downloads ?? [])
  const active = $derived(
    downloads.filter((d) => d.status === 'downloading').length,
  )

  let wasActive = 0
  $effect(() => {
    const now = active
    if (now < wasActive) onfinished?.()
    wasActive = now
  })

  /** Read the list now: after this page starts one */
  export function refresh() {
    return downloadsRead.refresh()
  }

  const cancelDownload = action(
    async (id: string) => {
      await api.cancelDownload(id)
      await downloadsRead.reload()
    },
    { doing: 'cancel the download' },
  )

  const pct = (download: ModelDownload) =>
    download.total
      ? Math.min(100, Math.round((100 * download.downloaded) / download.total))
      : null
  const progress = (download: ModelDownload) =>
    download.status === 'failed'
      ? (download.error ?? 'failed')
      : download.total
        ? `${gb(download.downloaded)} / ${gb(download.total)} GB`
        : `${gb(download.downloaded)} GB…`
</script>

<LoadState of={downloadsRead} label="downloads" quiet>
  {#each downloads.filter((d) => d.status === 'downloading' || (d.finished_at && Date.now() / 1000 - d.finished_at < 300)) as download (download.id)}
    <div class="dl">
      {#if download.status === 'downloading' || download.status === 'failed'}
        <!-- With no total to measure against, Carbon's bar just moves -->
        <ProgressBar
          size="sm"
          labelText={downloadLabel(download)}
          value={pct(download) ?? undefined}
          status={download.status === 'failed' ? 'error' : 'active'}
          helperText={progress(download)}
        />
      {:else}
        <span>{downloadLabel(download)}</span>
        <span class="muted">{download.status}</span>
      {/if}
      {#if download.status === 'downloading'}
        <Button
          kind="ghost"
          size="small"
          icon={Close}
          iconDescription="cancel this download - partial files resume on retry"
          onclick={() => cancelDownload.run(download.id)}
          disabled={cancelDownload.busy}
          aria-label="cancel downloading {downloadLabel(download)}"
        />
      {/if}
    </div>
  {/each}
</LoadState>

<style>
  .dl {
    display: flex;
    align-items: center;
    gap: var(--cds-spacing-05);
    max-width: 40rem;
  }
</style>
