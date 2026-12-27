<script lang="ts">
  import { Button } from 'carbon-components-svelte'
  // The job page's viewer: one of the job's outputs large, stepping through
  // them in the Results order, with what takes it further (its star, Save
  // as asset, Use as input…, its reference), a download, and "Note this
  // file" for a finished take of a request item; beside it what made it
  // (RecipePanel, its one read, which also says whether the file is
  // starred: the star waits for it). The open file is open= in the job route's
  // hash, written the way Back expects (mediaViewer.ts)
  import { tick } from 'svelte'
  import Edit from 'carbon-icons-svelte/lib/Edit.svelte'
  import { action } from '../action.svelte'
  import { api } from '../api'
  import DownloadLink from '../DownloadLink.svelte'
  import ReuseActions from '../gallery/ReuseActions.svelte'
  import { SAVING_ASSET, saveAsAsset } from '../gallery/saveAsAsset'
  import UseAsInput from '../gallery/UseAsInput.svelte'
  import type { MediaFile } from '../media'
  import { isStarKey } from '../mediaViewer'
  import { leafName } from '../names'
  import { starAction } from '../picks.svelte'
  import MediaViewer from '../ui/MediaViewer.svelte'
  import RecipePanel from '../ui/RecipePanel.svelte'
  import { workspace } from '../workspace.svelte'

  let {
    items,
    open = $bindable(null),
    onnote,
    listed = {},
  }: {
    items: MediaFile[]
    /** Whether each file is starred, as the Results listing read it */
    listed?: Record<string, boolean>
    open: string | null
    onnote?: (file: string) => void
  } = $props()

  // Whether each file is starred, as RecipePanel's read says, and the stars
  // set from here over it. Null until read: a toggle whose prior state is a
  // guess would offer an Undo that unstars a file starred elsewhere
  let starRead = $state<Record<string, boolean>>({})
  let starSet = $state<Record<string, boolean>>({})
  // How many stars this viewer has written, and the count at each file's
  // last one: a read asked before it may still hold the old star
  let writes = 0
  const wrote: Record<string, number> = {}
  // The listing's own word stands in while the read has not answered or
  // has failed; it was read once, so it never outranks the viewer's own
  const starredNow = (name: string): boolean | null =>
    starSet[name] ?? starRead[name] ?? listed[name] ?? null
  // S stars or unstars the open file, as the star's title says
  function starKey(e: KeyboardEvent, file: MediaFile): boolean {
    if (!isStarKey(e)) return false
    starring.toggle(file.name)
    return true
  }
  // A star is written in the open workspace, so its Undo is held to it
  const jobWorkspace = workspace.current
  const starring = starAction(api.setStarred, {
    read: starredNow,
    applied: (name, next) => {
      starSet[name] = next
      wrote[name] = ++writes
    },
    target: {
      now: () => workspace.current,
      away: `Nothing undone: ${jobWorkspace} is not the open workspace now.`,
    },
  })
  const saving = action(saveAsAsset, SAVING_ASSET)
  // Use as input…'s dialog, which holds the file it was chosen on
  let useInput = $state<UseAsInput>()

  // The note box is on the page, under the sheet: close first
  async function noteThis(name: string) {
    open = null
    await tick()
    onnote?.(name)
  }
</script>

{#snippet actions(file: MediaFile)}
  <ReuseActions
    {file}
    starred={starredNow(file.name)}
    saving={saving.busy}
    onstar={() => starring.toggle(file.name)}
    onsave={() => saving.run(file)}
    onuse={() => useInput?.show(file)}
  />
  <DownloadLink href={api.outputDownloadUrl(file.name, file.workspace)} />
  {#if onnote}
    <Button
      kind="tertiary"
      size="small"
      icon={Edit}
      aria-label="Note this file ({leafName(file.name)}) for the agent"
      onclick={() => noteThis(file.name)}
    >
      Note this file
    </Button>
  {/if}
{/snippet}

{#snippet aside(file: MediaFile)}
  {#key file.name}
    <RecipePanel
      name={file.name}
      source="output"
      workspace={file.workspace}
      stamp={() => writes}
      onread={(m, asked) => {
        // A read, and the quiet one after the gallery moves, is the
        // server's word: it outranks what this page wrote, unless it was
        // asked before that write
        if (asked < (wrote[file.name] ?? 0)) return
        starRead[file.name] = m.starred === true
        delete starSet[file.name]
      }}
    />
  {/key}
{/snippet}

<UseAsInput bind:this={useInput} />

<MediaViewer {items} bind:open {actions} {aside} onkey={starKey} />
