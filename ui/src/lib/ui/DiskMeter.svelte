<script lang="ts">
  import DataVolume from 'carbon-icons-svelte/lib/DataVolume.svelte'
  import { gbFromBytes } from '../format'

  // The room left on a volume: a bar for the share used and the words
  // "x / y GB free" (just "x GB free" when the volume's size is unknown,
  // and then no bar, since a share needs a total)
  let {
    freeBytes,
    totalBytes,
    title,
    icon = false,
  }: {
    freeBytes: number
    totalBytes?: number | null
    title?: string
    icon?: boolean
  } = $props()

  const usedPct = $derived(
    totalBytes
      ? Math.round((100 * (totalBytes - freeBytes)) / totalBytes)
      : null,
  )
</script>

<span class="disk" {title}>
  {#if icon}<DataVolume />{/if}
  {#if usedPct != null}
    <span class="diskbar"><span style="width: {usedPct}%"></span></span>
  {/if}
  {#if totalBytes}
    {gbFromBytes(freeBytes)} / {gbFromBytes(totalBytes)} GB free
  {:else}
    {gbFromBytes(freeBytes)} GB free
  {/if}
</span>

<style>
  .disk {
    display: inline-flex;
    align-items: center;
    gap: var(--cds-spacing-03);
    color: var(--cds-text-secondary);
    font-size: 0.85rem;
    white-space: nowrap;
  }
  .diskbar {
    width: 90px;
    height: 6px;
    background: var(--cds-border-subtle);
    overflow: hidden;
    display: inline-block;
  }
  .diskbar > span {
    display: block;
    height: 100%;
    background: var(--cds-text-secondary);
    opacity: 0.7;
  }
</style>
