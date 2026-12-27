<script lang="ts">
  import {
    Button,
    Link,
    SkeletonPlaceholder,
    Slider,
    Table,
    TableBody,
    TableCell,
    TableHeader,
    TableRow,
  } from 'carbon-components-svelte'
  // Two to four outputs side by side - the seed sweep, the int4 vs int8
  // pair, the 12 vs 30 steps - with the arguments that differ called out
  // and every video on one transport, so a difference in motion is seen at
  // the same frame rather than remembered across two players
  import SplitScreen from 'carbon-icons-svelte/lib/SplitScreen.svelte'
  import Pause from 'carbon-icons-svelte/lib/Pause.svelte'
  import Play from 'carbon-icons-svelte/lib/Play.svelte'
  import Close from 'carbon-icons-svelte/lib/Close.svelte'
  import { api } from '../api'
  import { untrack } from 'svelte'
  import {
    folderOf,
    hasPicture,
    outputMedia,
    viewLabels,
    withoutRun,
  } from '../media'
  import { openInHash } from '../mediaViewer'
  import { hashQuery, replaceRoute } from '../router.svelte'
  import { resource, type Resource } from '../resource.svelte'
  import Panel from '../Panel.svelte'
  import LoadState from '../ui/LoadState.svelte'
  import PageHeader from '../ui/PageHeader.svelte'
  import {
    argumentOf,
    cellFor,
    differingArguments,
    valueText,
    type Cell,
  } from '../compare'
  import { formatDuration } from '../format'
  import { versionTitle } from '../terms'
  import { SECTION_LABELS, backFrom, compareHref, wsHref } from '../routes'
  import { workspace } from '../workspace.svelte'
  import Markdown from '../ui/Markdown.svelte'
  import MediaBody from '../ui/MediaBody.svelte'
  import MediaViewer from '../ui/MediaViewer.svelte'
  import MissingFile from '../ui/MissingFile.svelte'
  import { missingFile } from '../missingFile.svelte'

  let { names }: { names: string[] } = $props()
  // The router hands a new array on every hashchange, the viewer's `?open=`
  // among them: what is compared changes only when the names themselves do
  const key = $derived(names.join('\n'))

  // A file's note or a new run shows within one feed interval. A cell that
  // already had its file keeps the metadata and run time it has - only a
  // cell that was missing its file, or is new, asks for them. `key` is read
  // before the first await, so new names reload loudly
  const comparison: Resource<Cell[]> = resource(
    async () => {
      void key
      const wanted = untrack(() => [...names])
      // Under two there is nothing to compare, so nothing is read
      if (wanted.length < 2) return []
      const held = new Map(
        untrack(() => comparison.data ?? []).map((c) => [c.name, c]),
      )
      // One read per folder the names list under (usually one), not the
      // whole listing. A folder renamed or removed lists nothing, so its
      // names fall to the missing-file cell, as a deleted file does
      const folders = [...new Set(wanted.map(folderOf))]
      const listings = await Promise.all(
        folders.map((folder) =>
          api.gallery(undefined, undefined, undefined, { folder }),
        ),
      )
      const byName = new Map(
        listings.flatMap(({ files }) => files.map((f) => [f.name, f] as const)),
      )
      return Promise.all(
        wanted.map((name) => {
          const file = byName.get(name) ?? null
          const had = held.get(name)
          return had?.file && had.meta && file
            ? Promise.resolve({ ...had, file })
            : cellFor(name, file)
        }),
      )
    },
    { watch: ['gallery'] },
  )
  const cells = $derived(comparison.data ?? [])
  // New names start the transport over, the clips with it
  $effect(() => {
    void key
    length = 0
    untrack(() => {
      for (const v of present()) v.pause()
      seek(0)
      playing = false
    })
  })

  const differing = $derived(differingArguments(cells.map((c) => c.meta)))

  // One transport for every video, kept by cell name
  let videos: Record<string, HTMLVideoElement> = {}
  let playing = $state(false)
  let time = $state(0)
  let length = $state(0)
  // The first video is the clock the slider reads, whatever cells precede it
  const clock = $derived(cells.find((c) => c.file?.kind === 'video')?.name)
  const present = () => Object.values(videos)
  // A quiet reload hands the same element over again: listen once per element
  const listening = new WeakSet<HTMLVideoElement>()
  function track(name: string, el: HTMLVideoElement | null) {
    if (!el) {
      delete videos[name]
      return
    }
    videos[name] = el
    const measure = () => (length = Math.max(length, el.duration))
    if (!listening.has(el)) {
      listening.add(el)
      el.addEventListener('timeupdate', () => {
        if (name === clock) time = el.currentTime
      })
      el.addEventListener('loadedmetadata', measure)
    }
    if (el.readyState >= 1) measure()
  }
  function playPause() {
    playing = !playing
    for (const v of present()) {
      if (!playing) v.pause()
      else void Promise.resolve(v.play()).catch(() => (playing = false))
    }
  }
  const galleryHref = $derived(wsHref(workspace.current, 'gallery'))
  // Where the comparison was opened from (`back=` in the hash), else the Gallery
  const from = $derived.by(() => {
    void names.join('\n')
    return backFrom(hashQuery().back)
  })
  const back = $derived(
    from ?? { href: galleryHref, label: SECTION_LABELS.ws.gallery },
  )
  function seek(to: number) {
    time = to
    for (const v of present()) v.currentTime = to
  }

  // The viewer steps through the pictures and clips compared, as the
  // Gallery's does: the open file is `open=` in the hash (mediaViewer.ts)
  // Two same-leaf files compared are told apart as the Gallery tells them
  const labelled = $derived.by(() => {
    const files = cells.flatMap((c) => (c.file ? [c.file] : []))
    return viewLabels(
      files.map((f) => f.name),
      withoutRun(files),
    )
  })
  const shown = (cell: Cell) =>
    cell.file ? labelled(outputMedia(cell.file, workspace.current)) : null
  const items = $derived(
    cells.flatMap((c) => {
      const tile = shown(c)
      return tile ? [tile] : []
    }),
  )
  let open = $state<string | null>(openInHash())
  // The viewer plays its own file: the synced clips stop under it
  $effect(() => {
    if (open === null || !playing) return
    playing = false
    for (const v of untrack(present)) v.pause()
  })
  // An open= naming no file compared is said and cleared (missingFile.svelte.ts)
  const stray = missingFile({
    open: () => open,
    known: () => comparison.status === 'ready',
    names: () => items.map((item) => item.name),
  })
  $effect(() => void (stray.missing && untrack(() => (open = null))))

  const without = (name: string) =>
    replaceRoute(
      compareHref(
        workspace.current,
        names.filter((n) => n !== name),
        from ?? undefined,
      ),
    )
</script>

<PageHeader title="Compare" {back} />

<MissingFile leaf={stray.missing} ondismiss={stray.dismiss} />

<LoadState
  of={comparison}
  label="the comparison"
  quiet={names.length < 2}
  empty={names.length < 2}
>
  {#snippet emptyIcon()}<SplitScreen size={32} />{/snippet}
  {#snippet emptyText()}<span>Nothing to compare yet.</span><br /><span>
      Tick two or more files in the Gallery, then press Compare.
    </span><br /><Link href={galleryHref}>Open the Gallery</Link>{/snippet}
  {#snippet skeleton()}{#if names.length >= 2}<div class="loading">
        {#each names as name (name)}<SkeletonPlaceholder />{/each}
      </div>{/if}{/snippet}
  {#if cells.some((c) => c.file?.kind === 'video')}
    <div class="transport">
      <Button
        kind="ghost"
        size="small"
        icon={playing ? Pause : Play}
        iconDescription={playing ? 'pause all' : 'play all'}
        onclick={playPause}
      />
      <Slider
        fullWidth
        hideLabel
        hideTextInput
        hideRangeLabels
        labelText="position in every video"
        max={length}
        step={0.01}
        value={time}
        on:input={({ detail }) => seek(detail)}
      />
      <span class="num muted">{time.toFixed(2)} s</span>
    </div>
  {/if}

  <div class="grid" style:--cols={cells.length}>
    {#each cells as cell (cell.name)}
      {const tile = $derived(shown(cell))}
      <figure class="cell">
        {#if !tile}
          <p class="muted">{cell.name} is no longer in the gallery.</p>
        {:else if hasPicture(tile.kind)}
          <button
            type="button"
            class="thumb"
            aria-label="Open {tile.label}"
            title="open this file large"
            onclick={() => (open = cell.name)}
          >
            <MediaBody
              file={tile}
              fit={false}
              controls={false}
              muted
              onvideo={(el) => track(cell.name, el)}
            />
          </button>
        {:else}
          <div class="sound">
            <MediaBody file={tile} fit={false} />
            <Button
              kind="tertiary"
              size="small"
              aria-label="Open {tile.label}"
              title="open this file large"
              onclick={() => (open = cell.name)}
            >
              Open
            </Button>
          </div>
        {/if}
        <span class="remove">
          <Button
            kind="ghost"
            size="small"
            icon={Close}
            iconDescription="Remove from comparison"
            tooltipAlignment="end"
            onclick={() => without(cell.name)}
          />
        </span>
        {#if cell.file}
          <figcaption>
            <span class="mono">{tile?.label}</span>
            {#if cell.file.version}<span
                class="num muted"
                title={versionTitle(cell.file.version)}
              >
                v{cell.file.version}
              </span>{/if}
            <span class="num muted">
              {valueText(argumentOf(cell.meta, 'model'))} · seed {valueText(
                argumentOf(cell.meta, 'seed'),
              )}{cell.took !== null ? ` · ${formatDuration(cell.took)}` : ''}
            </span>
            {#if cell.file.note}<div class="note">
                <Markdown source={cell.file.note} />
              </div>{/if}
          </figcaption>
        {/if}
      </figure>
    {/each}
  </div>

  {#if differing.length}
    <Panel title="What differs">
      <Table size="short">
        <TableBody>
          {#each differing as key (key)}
            <TableRow>
              <TableHeader scope="row">{key}</TableHeader>
              {#each cells as cell (cell.name)}
                <TableCell class="mono">
                  {valueText(argumentOf(cell.meta, key))}
                </TableCell>
              {/each}
            </TableRow>
          {/each}
        </TableBody>
      </Table>
    </Panel>
  {:else if cells.filter((c) => c.meta).length > 1}
    <p class="muted">
      Same model, seed and arguments - the files differ only in what the job
      did.
    </p>
  {/if}
</LoadState>

<MediaViewer {items} bind:open ongone={stray.gone} />

<style>
  .loading {
    display: flex;
    flex-wrap: wrap;
    gap: var(--cds-spacing-05);
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(var(--cols), minmax(0, 1fr));
    gap: var(--cds-spacing-04);
    margin-bottom: var(--cds-spacing-05);
  }
  @media (max-width: 640px) {
    .grid {
      grid-template-columns: 1fr;
    }
  }
  .cell {
    margin: 0;
    display: flex;
    flex-direction: column;
    gap: var(--cds-spacing-03);
    position: relative;
  }
  /* Over the picture's corner, on its own ground */
  .remove {
    position: absolute;
    top: var(--cds-spacing-02);
    right: var(--cds-spacing-02);
    background: var(--cds-layer);
  }
  .sound {
    display: flex;
    flex-direction: column;
    gap: var(--cds-spacing-03);
    align-items: flex-start;
  }
  .thumb {
    display: block;
    padding: 0;
    border: 0;
    background: none;
    cursor: zoom-in;
  }
  .cell :global(.media-body) {
    display: block;
    width: 100%;
    background: var(--cds-layer-accent);
    border: 1px solid var(--cds-border-subtle);
  }
  figcaption {
    display: flex;
    flex-wrap: wrap;
    gap: var(--cds-spacing-03);
    font-size: var(--cds-body-compact-01-font-size);
  }
  .mono {
    font-family: var(--cds-code-01-font-family);
  }
  .note {
    flex-basis: 100%;
  }
  .transport {
    display: flex;
    align-items: center;
    gap: var(--cds-spacing-03);
    margin-bottom: var(--cds-spacing-04);
  }
</style>
