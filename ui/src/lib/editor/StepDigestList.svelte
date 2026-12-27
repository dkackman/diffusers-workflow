<script lang="ts">
  import { FormHelperText } from 'carbon-components-svelte'
  import type { DigestLine } from '../digest'

  // A step's compact view: one line per area it sets, each a jump to that
  // area in the full view
  let {
    lines,
    onopen,
  }: {
    lines: DigestLine[]
    onopen: (section: string) => void
  } = $props()
</script>

<div class="digest">
  {#each lines as line (line.section)}
    <button
      class="digestline"
      onclick={() => onopen(line.section)}
      title="edit in full view"
    >
      <span class="muted">{line.section}</span>
      <span class="digesttext">{line.text}</span>
    </button>
  {:else}
    <FormHelperText>nothing set yet - switch to full to edit</FormHelperText>
  {/each}
</div>

<style>
  .digest {
    margin-top: var(--cds-spacing-03);
  }
  /* A row that is a button: the area's name, then what it holds */
  .digestline {
    display: grid;
    grid-template-columns: 6rem minmax(0, 1fr);
    gap: var(--cds-spacing-03);
    width: 100%;
    padding: var(--cds-spacing-02) var(--cds-spacing-03);
    border: 0;
    background: none;
    color: inherit;
    font: inherit;
    text-align: left;
    cursor: pointer;
  }
  .digestline:hover {
    background: var(--cds-layer-hover);
  }
  .digesttext {
    overflow-wrap: anywhere;
  }
</style>
