<script lang="ts">
  import { Tag } from 'carbon-components-svelte'
  // One file in the Gallery's grid: its tick for the bulk actions, and its
  // tile, which opens it in the viewer
  import type { MediaFile } from '../media'
  import type { Picks } from '../picks.svelte'
  import type { GalleryFile } from '../types'
  import PickBox from '../PickBox.svelte'
  import OutputTile from '../ui/OutputTile.svelte'
  import Time from '../ui/Time.svelte'
  import { versionTitle } from '../terms'
  import RoleTag from './RoleTag.svelte'

  let {
    file,
    tile,
    picks,
    changed,
    active,
    onopen,
  }: {
    file: GalleryFile
    tile: MediaFile
    picks: Picks
    /** Marked as another writer's change (resource's `changed`) */
    changed: boolean
    /** Open in the viewer */
    active: boolean
    onopen: () => void
  } = $props()
  const name = $derived(file.name)
</script>

<div class={['cellwrap', { picked: picks.has(name), 'row-changed': changed }]}>
  <PickBox {picks} {name} title="select this file for a bulk action" />
  <OutputTile
    file={tile}
    caption="clamp"
    {active}
    picked={picks.has(name)}
    onclick={onopen}
    title="Open this file, with what made it"
  >
    {#snippet badges()}
      <RoleTag role={file.role} />
      {#if file.version}
        <Tag size="sm" type="high-contrast" title={versionTitle(file.version)}>
          v{file.version}
        </Tag>
      {/if}
    {/snippet}
    {#snippet meta()}
      <span class="muted"><Time at={file.mtime} label="changed" /></span>
    {/snippet}
  </OutputTile>
</div>
