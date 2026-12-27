<script lang="ts" module>
  import { CHIP, type ItemRef } from './itemState'
  import TextButton from './TextButton.svelte'
  // Other items named in a sentence, each a way to its row with its state
  // in words: the row's "waits on" and the lines here
  export { deps }
</script>

<script lang="ts">
  import { Disclosure } from 'carbon-components-svelte'
  import AttemptStrip from './AttemptStrip.svelte'
  import NoteList from './NoteList.svelte'
  import { moreId, type ItemState, type Take } from './itemState'
  import { addRef } from './noteRefs'
  import { displayValue } from '../editor'
  import type { LedgerNoteRef, LedgerRequest } from '../types'

  // A row's open half: its takes, what it follows and what needs it, the
  // notes for the agent, then what it runs. Hidden, never removed, while
  // the row is closed: the notes' drafts are in here
  let {
    row,
    request,
    workspace,
    open,
    ongo,
    onreload,
    onaccept,
    onmove,
    onnote,
    pending = $bindable([]),
  }: {
    row: ItemState
    request: LedgerRequest
    workspace: string
    open: boolean
    ongo: (key: string) => void
    onreload: () => void | Promise<void>
    /** Accept a take; absent where no take can be accepted */
    onaccept?: (take: Take, job: string | null) => void
    /** "For the whole request instead" on this item's new note */
    onmove?: (text: string, refs: LedgerNoteRef[]) => void
    /** A take was noted or opened in the viewer, or a note's box opened: the
     * row stays open under what the person is doing in it */
    onnote?: () => void
    /** What the new note is about so far: the takes "Note this take" added */
    pending?: LedgerNoteRef[]
  } = $props()

  const item = $derived(row.item)
  const args = $derived(Object.entries(item.arguments ?? {}))
  // Open with takes, the row's picture steps aside: this starts at the grip
  const under = $derived(open && item.attempts.length > 0)

  let notes = $state<ReturnType<typeof NoteList>>()
  /** Open the new note's box and focus it, seeded with a draft and refs */
  export function add(seed?: { text: string; refs: LedgerNoteRef[] }) {
    return notes?.add(seed)
  }
  /** "Note this take": the take, and its proof file, join the new note */
  function noteTake(take: Take) {
    const { job, output } = take.attempt
    pending = addRef(pending, {
      item: item.key,
      job,
      ...(output ? { output: output.name } : {}),
    })
    onnote?.()
    void add()
  }
</script>

{#snippet deps(list: ItemRef[], go: (key: string) => void)}
  {#each list as dep, i (i)}
    {i ? ', ' : ''}<TextButton class="ref" onclick={() => go(dep.key)}>
      {dep.title}
    </TextButton><span class={{ bad: dep.display === 'failed' }}>
      {` (${CHIP[dep.display].word})`}
    </span>
  {/each}
{/snippet}

<div class={['more', { under }]} id={moreId(item.key)} hidden={!open}>
  {#if open && item.attempts.length}
    <AttemptStrip
      {item}
      {workspace}
      onaccept={item.dropped ? undefined : onaccept}
      onnote={item.dropped || request.state !== 'open' ? undefined : noteTake}
      onview={onnote}
    />
  {/if}
  {#if row.after.length}
    <p class="sub">after: {@render deps(row.after, ongo)}</p>
  {/if}
  {#if row.neededBy.length}
    <p class="sub">needed by: {@render deps(row.neededBy, ongo)}</p>
  {/if}
  <NoteList
    bind:this={notes}
    bind:pendingRefs={pending}
    notes={item.notes}
    {request}
    item={item.key}
    {workspace}
    about={item.title}
    {ongo}
    {onmove}
    onopen={onnote}
    onchanged={onreload}
  />
  <!-- What it runs is detail: after the notes, folded -->
  {#if item.workflow}
    <Disclosure align="start" data-testid="item-runs">
      <span slot="summary">
        Runs <code>{item.workflow}</code>{args.length
          ? ` with ${args.length} ${args.length === 1 ? 'argument' : 'arguments'}`
          : ''}
      </span>
      {#if args.length}
        <ul class="args">
          {#each args as [name, value] (name)}
            <li title={displayValue(value)}>{name} = {displayValue(value)}</li>
          {/each}
        </ul>
      {:else}
        <p class="sub muted">No arguments.</p>
      {/if}
    </Disclosure>
  {/if}
</div>

<style>
  .more {
    display: flex;
    flex-direction: column;
    gap: var(--cds-spacing-04);
    /* under the main column: past the handle and the proof (--handle is
       the row's) */
    padding: 0 0 var(--cds-spacing-05)
      calc(var(--handle) + 96px + 2 * var(--cds-spacing-04));
  }
  .more.under {
    padding-left: calc(var(--handle) + var(--cds-spacing-04));
  }
  .more[hidden] {
    display: none;
  }
  .sub {
    margin: 0;
    font-size: var(--cds-body-compact-01-font-size);
  }
  .args {
    list-style: none;
    margin: var(--cds-spacing-02) 0 0;
    padding: 0;
    font-family: var(--cds-code-01-font-family);
    font-size: var(--cds-label-01-font-size);
  }
  .args li {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  @container (max-width: 640px) {
    .more,
    .more.under {
      padding-left: calc(var(--handle) + var(--cds-spacing-03));
    }
  }
</style>
