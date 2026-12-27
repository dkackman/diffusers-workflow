<script lang="ts">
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
    <p class="hint">nothing set yet - switch to full to edit</p>
  {/each}
</div>

<style>
  .digest {
    margin-top: var(--space-2);
  }
  /* A row that is a button: the area's name, then what it holds */
  .digestline {
    display: grid;
    grid-template-columns: 6rem minmax(0, 1fr);
    gap: var(--space-2);
    width: 100%;
    padding: var(--space-1) var(--space-2);
    border: 0;
    background: none;
    color: inherit;
    font: inherit;
    text-align: left;
    cursor: pointer;
  }
  .digestline:hover {
    background: var(--accent);
  }
  .digesttext {
    overflow-wrap: anywhere;
  }
</style>
