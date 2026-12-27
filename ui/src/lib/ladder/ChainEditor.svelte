<script lang="ts">
  import { Button, Link, Tag } from 'carbon-components-svelte'
  import { tick } from 'svelte'
  import ArrowDown from 'carbon-icons-svelte/lib/ArrowDown.svelte'
  import ArrowUp from 'carbon-icons-svelte/lib/ArrowUp.svelte'
  import Close from 'carbon-icons-svelte/lib/Close.svelte'
  import { serverHref } from '../routes'
  import type { PreferenceCheck, PreferenceTierCheck } from '../types'
  import AddTarget from './AddTarget.svelte'
  import {
    downloadNote,
    keyLabel,
    reasonText,
    refusalLead,
  } from './preferenceCopy'
  import {
    added,
    moved,
    removed,
    targetArguments,
    targetDevices,
    targetName,
    type Ladder,
  } from './ladderDraft'

  // A preference's tiers as chains being edited (#1762, spec §5): each tier
  // its targets left to right in the order they are tried, to drag, move
  // with Alt+←/→ or the arrow buttons, remove, and add to. Each chip shows
  // what the live dry run (`answer`) says of it on this host. The draft is
  // the caller's (bound); Save and Discard are the card's
  let {
    draft = $bindable(),
    catalog,
    answer,
    checking = false,
    contract,
    judged = [],
    defaultTier,
  }: {
    draft: Ladder
    /** The workflow names a target may name */
    catalog: readonly string[]
    /** The latest dry run of the draft; null before one lands */
    answer: PreferenceCheck | null
    /** `answer` is not yet this draft's: the chips are dimmed meanwhile */
    checking?: boolean
    /** The arguments every target of the key takes, when the key ships one */
    contract?: { required: string[]; optional: string[] }
    /** The targets the last full read judged on this host (each pick and
     * each skip): a pick outside them was never access-checked */
    judged?: readonly string[]
    defaultTier?: string
  } = $props()

  const HINTS: Record<string, string> = {
    draft: 'fastest',
    best: 'highest quality',
  }

  type Shown = {
    tone: 'good' | 'warn' | 'bad' | null
    struck: boolean
    lines: string[]
    /** A download the pick needs before its first job */
    download: string | null
  }

  const known = $derived(new Set(judged))

  /** What the dry run says of one target in a tier: the `nth` chip of that
   * name, since a model may stand in a tier once per device. A tier is tried
   * in order, so its skips come first, then the one that runs, then the rest */
  function shown(
    check: PreferenceTierCheck | undefined,
    name: string,
    nth: number,
  ): Shown {
    const out: Shown = { tone: null, struck: false, lines: [], download: null }
    if (!check) return out
    const skips = (
      (check.skipped ?? []) as { workflow?: string; reason?: string }[]
    ).filter((s) => s.workflow === name)
    if (nth < skips.length) {
      out.struck = true
      out.lines.push(reasonText(skips[nth].reason ?? ''))
    } else if (check.target === name && nth === skips.length) {
      out.tone = 'good'
      out.lines.push('runs here')
      const note = downloadNote(check.notes ?? [])
      if (note) {
        out.tone = 'warn'
        out.download = note.text
      }
      if (!known.has(name)) out.lines.push('access checked on save')
    } else if (check.after?.includes(name)) {
      out.lines.push('fallback, not checked here')
    }
    const warnings = check.warnings?.[name] ?? []
    if (warnings.length) {
      out.tone = 'warn'
      out.lines.push(...warnings)
    }
    const error = check.target_errors?.[name]
    if (error) {
      out.tone = 'bad'
      out.lines.push(error)
    }
    return out
  }

  // One tier's list element, to put focus back on a chip a key moved
  const lists: Record<string, HTMLElement | null> = {}
  async function move(tier: string, i: number, by: number, refocus = false) {
    const next = moved(draft[tier], i, by)
    if (next === draft[tier]) return
    draft[tier] = next
    if (!refocus) return
    await tick()
    const to = Math.max(0, Math.min(next.length - 1, i + by))
    lists[tier]?.querySelectorAll<HTMLElement>('li.target')[to]?.focus()
  }

  function keydown(event: KeyboardEvent, tier: string, i: number) {
    if (!event.altKey) return
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
    event.preventDefault()
    void move(tier, i, event.key === 'ArrowLeft' ? -1 : 1, true)
  }

  // A drag within one tier: the chip picked up, dropped on another's place
  let dragging = $state<{ tier: string; i: number } | null>(null)
  function drop(event: DragEvent, tier: string, to: number) {
    event.preventDefault()
    const from = dragging
    dragging = null
    if (!from || from.tier !== tier) return
    void move(tier, from.i, to - from.i)
  }
</script>

<div class={['chains', { checking }]} aria-busy={checking}>
  {#if contract?.required.length}
    <p class="contract muted">
      Every model here must take: {contract.required.join(', ')}
    </p>
  {/if}
  <p class="order muted" aria-hidden="true">try in order →</p>
  {#each Object.keys(draft) as tier (tier)}
    {const check = $derived(answer?.tiers[tier])}
    <div class="tier" data-tier={tier}>
      <h3>
        {keyLabel(tier)}
        {#if tier === defaultTier}<Tag size="sm" type="blue">default</Tag>
        {:else if HINTS[tier]}<span class="note">{HINTS[tier]}</span>{/if}
      </h3>
      <div class="row">
        {#if draft[tier].length}
          <ol
            class="chain"
            aria-label="{tier}, in the order tried"
            bind:this={lists[tier]}
          >
            {#each draft[tier] as target, i (i + targetName(target))}
              {const name = $derived(targetName(target))}
              {const nth = $derived(
                draft[tier].slice(0, i).filter((t) => targetName(t) === name)
                  .length,
              )}
              {const state = $derived(shown(check, name, nth))}
              <!-- A chip is a list item that takes focus so Alt+←/→ can move
                   it, and that drags; its own buttons are the fallback -->
              <!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
              <li
                class={[
                  'target',
                  {
                    good: state.tone === 'good',
                    warn: state.tone === 'warn',
                    bad: state.tone === 'bad',
                    dragging: dragging?.tier === tier && dragging.i === i,
                  },
                ]}
                tabindex={0}
                draggable="true"
                aria-keyshortcuts="Alt+ArrowLeft Alt+ArrowRight"
                onkeydown={(e) => keydown(e, tier, i)}
                ondragstart={(e) => {
                  dragging = { tier, i }
                  e.dataTransfer?.setData('text/plain', name)
                }}
                ondragend={() => (dragging = null)}
                ondragover={(e) => {
                  if (dragging?.tier === tier) e.preventDefault()
                }}
                ondrop={(e) => drop(e, tier, i)}
              >
                <span class="head">
                  {#if state.struck}
                    <s><code>{name}</code></s>
                  {:else}
                    <code>{name}</code>
                  {/if}
                  <span class="moves">
                    <Button
                      kind="ghost"
                      size="small"
                      icon={ArrowUp}
                      iconDescription="Try earlier"
                      aria-label="Move {name} up"
                      disabled={i === 0}
                      onclick={() => move(tier, i, -1)}
                    />
                    <Button
                      kind="ghost"
                      size="small"
                      icon={ArrowDown}
                      iconDescription="Try later"
                      aria-label="Move {name} down"
                      disabled={i === draft[tier].length - 1}
                      onclick={() => move(tier, i, 1)}
                    />
                    <Button
                      kind="ghost"
                      size="small"
                      icon={Close}
                      iconDescription="Remove"
                      aria-label="Remove {name}"
                      onclick={() => (draft[tier] = removed(draft[tier], i))}
                    />
                  </span>
                </span>
                {#each targetDevices(target) as device (device)}
                  <span class="note">{device} only</span>
                {/each}
                {#if targetArguments(target).length}
                  <span class="note">
                    with {targetArguments(target).join(', ')}
                  </span>
                {/if}
                {#each state.lines as line, n (n)}
                  <span class="note state">{line}</span>
                {/each}
                {#if state.download}
                  <Link inline href={serverHref('models', 'downloaded')}>
                    {state.download}
                  </Link>
                {/if}
              </li>
              {#if i < draft[tier].length - 1}
                <li class="arrow" aria-hidden="true">→</li>
              {/if}
            {/each}
          </ol>
        {:else}
          <p class="none muted">No models: requests at this tier are refused</p>
        {/if}
        <AddTarget
          {tier}
          {catalog}
          onadd={(name, devices) =>
            (draft[tier] = added(draft[tier], name, devices))}
        />
      </div>
      {#if check?.error && draft[tier].length}
        <p class="nothing bad">
          {refusalLead(check.error, check.skipped ?? [])}
        </p>
      {/if}
    </div>
  {/each}
</div>

<style>
  .chains {
    display: flex;
    flex-direction: column;
    gap: var(--cds-spacing-04);
    font-size: var(--cds-body-compact-01-font-size);
  }
  p {
    margin: 0;
  }
  .order {
    margin-bottom: calc(-1 * var(--cds-spacing-03));
  }
  h3 {
    display: flex;
    align-items: center;
    gap: var(--cds-spacing-03);
    margin: 0 0 var(--cds-spacing-03);
  }
  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-03);
  }
  .chain {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-03);
    margin: 0;
    padding: 0;
    list-style: none;
  }
  .target {
    display: inline-flex;
    flex-direction: column;
    align-items: flex-start;
    gap: var(--cds-spacing-01);
    padding: var(--cds-spacing-02) var(--cds-spacing-03);
    border: 1px solid var(--cds-border-subtle);
    background: var(--cds-layer-accent);
    cursor: grab;
  }
  .checking .target {
    opacity: 0.6;
  }
  .target.dragging {
    opacity: 0.5;
  }
  .target.good {
    border-color: var(--cds-support-success);
  }
  .target.good .state {
    color: var(--cds-support-success);
  }
  .target.warn {
    border-color: var(--cds-status-yellow-outline);
  }
  .target.warn .state {
    color: var(--cds-status-yellow-outline);
  }
  .target.bad {
    border-color: var(--cds-text-error);
  }
  .target.bad .state {
    color: var(--cds-text-error);
  }
  .head {
    display: inline-flex;
    align-items: center;
    gap: var(--cds-spacing-02);
  }
  .moves {
    display: inline-flex;
  }
  .note {
    font-size: var(--cds-label-01-font-size);
    font-weight: 400;
    color: var(--cds-text-secondary);
  }
  .arrow {
    color: var(--cds-text-secondary);
  }
  .nothing {
    margin-top: var(--cds-spacing-02);
  }
</style>
