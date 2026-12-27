<script lang="ts">
  // One card's line in WorkerList and CardMemoryList: its name, then what
  // is read of it
  import type { Snippet } from 'svelte'

  let {
    name,
    title = name,
    children,
  }: { name: string; title?: string; children: Snippet } = $props()
</script>

<li>
  <span class="card" {title}>{name}</span>
  {@render children()}
</li>

<style>
  li {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0 var(--cds-spacing-04);
  }
  .card {
    font-family: var(--cds-code-01-font-family);
    font-size: var(--cds-body-compact-01-font-size);
  }
</style>
