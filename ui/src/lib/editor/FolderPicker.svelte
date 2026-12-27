<script lang="ts">
  import { Select, SelectItem, TextInput } from 'carbon-components-svelte'
  import { NEW_FOLDER } from '../editorShell.svelte'

  // Which folder a save lands in: the root, an existing folder from the
  // listing, or a new one named in the field that appears beside it
  let {
    folder = $bindable(),
    newFolder = $bindable(),
    folders,
    id = undefined,
    newFolderTitle,
  }: {
    folder: string
    newFolder: string
    folders: string[]
    id?: string
    newFolderTitle: string
  } = $props()
</script>

<Select
  class="folderpick"
  labelText="folder"
  {id}
  bind:selected={folder}
  title="folder to save into"
>
  <SelectItem value="" text="(root)" />
  {#each folders as existing (existing)}<SelectItem
      value={existing}
      text="{existing}/"
    />{/each}
  <SelectItem value={NEW_FOLDER} text="new folder…" />
</Select>
{#if folder === NEW_FOLDER}
  <TextInput
    class="newfolder"
    labelText="new folder"
    bind:value={newFolder}
    placeholder="folder name"
    title={newFolderTitle}
  />
{/if}
