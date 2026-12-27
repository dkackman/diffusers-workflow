<script lang="ts">
  // The gallery's role and star chips: which roles the grid shows, and
  // whether only starred files
  import { SelectableTag } from 'carbon-components-svelte'
  import type { OutputRole } from '../types'

  let {
    roles = $bindable(),
    starredOnly = $bindable(),
  }: { roles: OutputRole[]; starredOnly: boolean } = $props()

  // Never both off: an empty grid is not a state worth offering
  function toggleRole(which: OutputRole) {
    const next = roles.includes(which)
      ? roles.filter((r) => r !== which)
      : [...roles, which]
    roles = next.length ? next : [which === 'final' ? 'intermediate' : 'final']
  }
</script>

<div class="rolechips" role="group" aria-label="filter by role">
  {#each ['final', 'intermediate'] as const as which (which)}
    <SelectableTag
      bind:selected={() => roles.includes(which), () => toggleRole(which)}
      title={which === 'final'
        ? 'what the jobs were for'
        : "the steps' working files, kept along the way"}
    >
      {which === 'final' ? 'Final' : 'Intermediate'}
    </SelectableTag>
  {/each}
  <SelectableTag bind:selected={starredOnly} title="only the files you starred">
    Starred
  </SelectableTag>
</div>

<style>
  .rolechips {
    display: flex;
    gap: var(--cds-spacing-02);
  }
</style>
