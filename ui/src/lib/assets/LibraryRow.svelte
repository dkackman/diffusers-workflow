<script lang="ts">
  import { Button } from '../kit/button'
  import Upload from '@lucide/svelte/icons/upload'
  import GroupHeading from '../ui/GroupHeading.svelte'
  import { ASSET_FOLDERS } from '../libraries'
  import type { AssetLibrary } from '../types'

  // A library section's header: the label, the count, the folder it reads,
  // and the one action that library offers
  let {
    section,
    open,
    shared,
    busy,
    ontoggle,
    onupload,
  }: {
    section: AssetLibrary & { label: string; assets: unknown[] }
    open: boolean
    shared: boolean
    busy: boolean
    ontoggle: () => void
    onupload: (target: 'workspace' | 'shared') => void
  } = $props()
</script>

<div class="libraryrow">
  <GroupHeading
    size="library"
    label={section.label}
    count={section.assets.length}
    collapsed={!open}
    {ontoggle}
    title={open ? 'collapse this library' : 'expand this library'}
  />
  <span class="path muted">{ASSET_FOLDERS[section.origin]}</span>
  <span class="flex-1"></span>
  {#if !section.writable}
    <span class="muted" title="read-only: this server cannot write to it">
      read-only
    </span>
  {:else if section.origin === 'common' && shared}
    <!-- Only on the Shared assets page: a workspace's page shows just the
         shared assets its workflows use, so an upload there would vanish
         from the section it was made in -->
    <Button
      size="sm"
      onclick={() => onupload('shared')}
      disabled={busy}
      title="lands in the shared asset library - visible from every workspace under this root and cannot be moved afterwards"
    >
      <Upload />
      Upload to shared
    </Button>
  {:else if section.origin === 'workspace'}
    <Button size="sm" onclick={() => onupload('workspace')} disabled={busy}>
      <Upload />
      Upload
    </Button>
  {/if}
</div>

<style>
  /* A library section header: the label, the count, the folder it reads,
     and the one action that library offers */
  .libraryrow {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
    margin: var(--space-5) 0 var(--space-2);
    padding-bottom: var(--space-1);
    border-bottom: 1px solid var(--border);
  }
  .path {
    font-family: var(--font-mono);
    word-break: break-all;
  }
</style>
