<script lang="ts">
  import { Button } from 'carbon-components-svelte'
  import ClampedText from '../ui/ClampedText.svelte'
  import Time from '../ui/Time.svelte'
  import { foldChanges, stateChange, who } from './planChanges'
  import { lineOf, type PlanChange, type Since } from './planDiff'
  import type { LedgerHistoryEntry } from '../types'

  // The request's history, newest first: the agent's `why` on each write
  // is the only thing it ever says to the user, so its latest leads. A run
  // of the user's own writes is one line until asked for. Under a write
  // read while the page was open, what it changed (`diffs`); above
  // them all, what changed since this browser last looked (`since`)
  let {
    history,
    revision,
    heading = true,
    diffs = {},
    since = null,
    ondismiss,
  }: {
    history: LedgerHistoryEntry[]
    revision: number
    /** False inside a fold whose summary already names it */
    heading?: boolean
    /** What each write changed, by the revision a read brought */
    diffs?: Record<number, PlanChange[]>
    since?: Since | null
    ondismiss?: () => void
  } = $props()

  const FIRST = 5
  const changes = $derived(foldChanges(history))
  const oldest = $derived(Math.min(...history.map((entry) => entry.revision)))
  let all = $state(false)
  // The runs the reader opened, by the revision of their newest entry
  let opened = $state<number[]>([])
  const shown = $derived(all ? changes : changes.slice(0, FIRST))
  const seconds = (at: string) => Date.parse(at) / 1000
</script>

{#snippet lines(list: PlanChange[])}
  <ul class="diff">
    {#each list as change, i (i)}<li>{lineOf(change)}</li>{/each}
  </ul>
{/snippet}

{#snippet line(entry: LedgerHistoryEntry)}
  {const turned = $derived(stateChange(entry, entry.revision === oldest))}
  <div class="entry" id="plan-change-r{entry.revision}">
    <p class="head">
      <span class="num">r{entry.revision}</span>
      <span class="muted">
        <Time at={seconds(entry.at)} mode="exact" />
      </span>
      <span class="by">{who(entry)}</span>
      {#if turned}<span class="state">{turned}</span>{/if}
    </p>
    <p class="why">{entry.why}</p>
    {#if diffs[entry.revision]?.length}
      {@render lines(diffs[entry.revision])}
    {/if}
    {#if entry.goal && entry.revision !== oldest}
      <div class="goal">
        <span class="muted">goal changed:</span>
        <ClampedText text={entry.goal} lines={2} />
      </div>
    {/if}
  </div>
{/snippet}

<section class="changes">
  {#if heading}<h2>Plan changes ({history.length})</h2>{/if}
  <p class="muted now">now at <span class="num">r{revision}</span></p>
  {#if since}
    <div class="since">
      <p class="head">
        <span>Since you last looked (r{since.from} to r{since.to})</span>
        <Button kind="ghost" size="small" onclick={() => ondismiss?.()}>
          Dismiss
        </Button>
      </p>
      {@render lines(since.changes)}
    </div>
  {/if}
  <ol>
    {#each shown as change (change.kind === 'entry' ? change.entry.revision : change.entries[0].revision)}
      <li>
        {#if change.kind === 'entry'}
          {@render line(change.entry)}
        {:else}
          {const id = $derived(change.entries[0].revision)}
          {const last = $derived(change.entries[change.entries.length - 1])}
          <p class="head">
            <span class="num">r{last.revision}–r{id}</span>
            <span class="by">you, {change.entries.length} edits</span>
            <Button
              kind="ghost"
              size="small"
              aria-expanded={opened.includes(id)}
              onclick={() =>
                (opened = opened.includes(id)
                  ? opened.filter((r) => r !== id)
                  : [...opened, id])}
            >
              {opened.includes(id) ? 'hide' : 'show'}
            </Button>
          </p>
          {#if opened.includes(id)}
            <div class="run">
              {#each change.entries as entry (entry.revision)}
                {@render line(entry)}
              {/each}
            </div>
          {/if}
        {/if}
      </li>
    {/each}
  </ol>
  {#if changes.length > FIRST}
    <Button
      kind="ghost"
      size="small"
      aria-expanded={all}
      onclick={() => (all = !all)}
    >
      {all ? 'show fewer' : `show all ${changes.length}`}
    </Button>
  {/if}
</section>

<style>
  h2 {
    margin: 0;
  }
  .now {
    font-size: var(--cds-label-01-font-size);
    margin: 0 0 var(--cds-spacing-03);
  }
  ol {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--cds-spacing-04);
    font-size: var(--cds-body-compact-01-font-size);
  }
  p {
    margin: 0;
  }
  .head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0 var(--cds-spacing-03);
    font-size: var(--cds-label-01-font-size);
  }
  .by,
  .state {
    font-family: var(--cds-code-01-font-family);
  }
  .state {
    font-weight: 600;
  }
  .why {
    font-size: var(--cds-body-compact-01-font-size);
    overflow-wrap: anywhere;
  }
  .goal {
    margin-top: var(--cds-spacing-02);
  }
  .diff {
    margin: var(--cds-spacing-02) 0 0;
    padding-left: var(--cds-spacing-05);
    overflow-wrap: anywhere;
  }
  .since {
    margin: 0 0 var(--cds-spacing-04);
    padding: var(--cds-spacing-03) var(--cds-spacing-04);
    border-left: 2px solid var(--cds-border-subtle);
    font-size: var(--cds-body-compact-01-font-size);
  }
  .run {
    display: flex;
    flex-direction: column;
    gap: var(--cds-spacing-03);
    margin-top: var(--cds-spacing-03);
    padding-left: var(--cds-spacing-04);
    border-left: 1px solid var(--cds-border-subtle);
  }
</style>
