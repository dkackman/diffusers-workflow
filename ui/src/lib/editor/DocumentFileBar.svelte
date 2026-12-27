<script lang="ts">
  import type { Snippet } from 'svelte'
  import ChevronUp from '@lucide/svelte/icons/chevron-up'
  import FileCog from '@lucide/svelte/icons/file-cog'
  import FolderPicker from './FolderPicker.svelte'
  import RemoteChanged from '../ui/RemoteChanged.svelte'
  import { Button } from '../kit/button'
  import Box from '../ui/Box.svelte'
  import CopyButton from '../ui/CopyButton.svelte'
  import TextField from '../ui/TextField.svelte'
  import Time from '../ui/Time.svelte'
  import type { DocumentEditor } from '../editorShell.svelte'
  import { workspace } from '../workspace.svelte'

  // Where a document saves, and what it says about itself: the full fields
  // while open, a path chip once it has a name - and, above them, that the
  // saved file changed under unsaved edits, or was deleted. A bar given no
  // `fileOpen` stays open; one given it collapses.
  let {
    ed,
    dir,
    folders,
    reference = '',
    extra = undefined,
    fileOpen = $bindable(undefined),
    noun = 'workflow',
    described = true,
    changed = undefined,
  }: {
    ed: DocumentEditor<{ description?: string }>
    /** The directory the document saves under, for the path shown */
    dir: string
    folders: string[]
    /** How another document names this one, shown beside a copy button */
    reference?: string
    /** Fields ahead of the folder: a workflow's workspace and start-from */
    extra?: Snippet
    fileOpen?: boolean
    noun?: 'workflow' | 'prompt'
    /** Whether the bar holds the description field (a prompt's is in its form) */
    described?: boolean
    /** When the saved file last changed (unix seconds), from the listing */
    changed?: number
  } = $props()

  const open = $derived(fileOpen ?? true)

  const savePreview = $derived.by(() => {
    const directory = ed.directory()
    const file = ed.saveName || 'unnamed'
    return `${dir}/${directory ? directory + '/' : ''}${file}.json`
  })
</script>

{#snippet stamp()}
  {#if changed}
    <span class="muted stamp">
      <Time at={changed} mode="exact" label="changed" />
    </span>
  {/if}
{/snippet}

{#snippet refcopy()}
  {#if reference}
    <code class="refhint" title="use the stored {noun} from any workflow">
      {reference}
    </code>
    <CopyButton text={reference} label="copy reference to clipboard" />
  {/if}
{/snippet}

{#if ed.remote !== 'same'}
  <RemoteChanged
    label={ed.loadedPath ?? 'this file'}
    gone={ed.remote === 'gone'}
    ontheirs={() => ed.takeTheirs()}
    onmine={() => ed.keepMine()}
  />
{/if}
{#if ed.loadState === 'loaded' && !ed.writable}
  <p class="hint">
    This is an example, so it can't be changed in place. Save makes your own
    copy in {workspace.current}.
  </p>
{/if}
{#if open}
  <Box>
    <div class="filegrid">
      {@render extra?.()}

      <FolderPicker
        id="doc-folder"
        bind:folder={ed.folder}
        bind:newFolder={ed.newFolder}
        {folders}
        newFolderTitle="name for the new folder at the root of the {noun} directory"
      />

      <TextField
        class="savename"
        label="file name"
        hint="saved as .json"
        id="doc-savename"
        bind:value={ed.saveName}
        placeholder={noun === 'prompt' ? 'MyPrompt' : 'MyWorkflow'}
      />

      {#if described}
        <TextField
          label="description"
          id="doc-description"
          spellcheck="true"
          value={ed.doc.description ?? ''}
          placeholder="shown on the card"
          title="a short description of what this file does"
          oninput={(e) => {
            const v = e.currentTarget.value
            if (v) ed.doc.description = v
            else delete ed.doc.description
          }}
        />
      {/if}
    </div>
    <div class="filefoot">
      <span class="muted path">{savePreview}</span>
      {@render stamp()}
      {@render refcopy()}
      {#if fileOpen !== undefined}
        <Button
          variant="outline"
          size="sm"
          onclick={() => (fileOpen = false)}
          disabled={!ed.saveName}
          title="collapse the file settings"
        >
          <ChevronUp />
          done
        </Button>
      {/if}
    </div>
  </Box>
{:else}
  <div class="savebar">
    <Button
      variant="ghost"
      size="sm"
      onclick={() => (fileOpen = true)}
      title="change the folder, file name or description"
      style="max-width: 100%"
    >
      <FileCog />
      <span class="path">{savePreview}</span>
    </Button>
    {#if ed.doc.description}
      <span class="muted desc">{ed.doc.description}</span>
    {/if}
    {@render stamp()}
    {@render refcopy()}
  </div>
{/if}

<style>
  .savebar,
  .filefoot {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2) var(--space-4);
    min-width: 0;
  }
  .savebar .desc {
    flex: 1;
  }
  .path,
  .savebar .desc {
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .path {
    font-family: var(--font-mono);
    font-size: var(--text-xs);
    overflow-wrap: anywhere;
  }
  .stamp {
    font-size: var(--text-xs);
    white-space: nowrap;
  }
  .filegrid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(16rem, 100%), 1fr));
    gap: var(--space-4);
  }
  .filefoot {
    justify-content: space-between;
    margin-top: var(--space-4);
  }
</style>
