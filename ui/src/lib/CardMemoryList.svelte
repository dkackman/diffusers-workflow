<script lang="ts">
  import DeviceRow from './DeviceRow.svelte'
  import type { CardReading } from './cardMemory'
  import { gbFromMb } from './format'

  // One line per card's VRAM reading. Shared by the status popover and the
  // server page; a reading taken while a job held the card is marked stale
  // with its age, since it is the run's last report rather than a measure
  let { cards }: { cards: CardReading[] } = $props()
  const gb = gbFromMb
</script>

{#if cards.some((c) => c.available)}
  <ul>
    {#each cards as c, i (c.device ?? i)}
      <DeviceRow name={c.device ?? c.name ?? 'GPU'} title={c.name ?? ''}>
        {#if c.available}
          <span class="num">
            {gb(c.allocatedMb)}{#if c.totalMb}&nbsp;/ {gb(c.totalMb)}{/if} GB
          </span>
          {#if c.freeMb != null}
            <span class="muted">{gb(c.freeMb)} GB free</span>
          {/if}
          {#if c.reservedMb != null}
            <span class="muted">{gb(c.reservedMb)} GB reserved</span>
          {/if}
          {#if !c.totalMb}
            <span class="muted">(this backend reports allocated only)</span>
          {/if}
          {#if !c.live && c.ageSeconds != null}
            <span class="muted" title="the last reading; the card is busy">
              {Math.round(c.ageSeconds)}s ago
            </span>
          {/if}
        {:else}
          <span class="muted">no reading yet</span>
        {/if}
      </DeviceRow>
    {/each}
  </ul>
{:else}
  <span class="muted">no reading yet</span>
{/if}

<style>
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: grid;
    gap: var(--cds-spacing-02);
  }
</style>
