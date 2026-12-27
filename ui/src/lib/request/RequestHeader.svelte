<script lang="ts">
  import {
    Button,
    Callout,
    NotificationActionButton,
  } from 'carbon-components-svelte'
  import type { Snippet } from 'svelte'
  import NoteList from './NoteList.svelte'
  import RequestProgress from './RequestProgress.svelte'
  import StateTag from './StateTag.svelte'
  import TextButton from './TextButton.svelte'
  import { CHIP, type PlanState } from './itemState'
  import { listening } from './listening.svelte'
  import { notesWaiting } from './noteState'
  import type { ReviewCountdown } from './review.svelte'
  import { bannerText, holdGroup, runNowKeys } from './reviewText'
  import { agentSaid, needsParts, standing } from './standing'
  import { formatMinutes, formatSpent } from '../format'
  import { requestQuery } from '../requestFilter'
  import { SECTION_LABELS, wsHref } from '../routes'
  import PageHeader from '../ui/PageHeader.svelte'
  import Time from '../ui/Time.svelte'
  import type { LedgerNoteRef, LedgerRequest } from '../types'

  // Where the ask stands, before anything else on the page: what is
  // happening, what wants the user, how far along it is and what it cost.
  // `actions` is the place of the page's one filled button
  let {
    request,
    plan,
    workspace,
    onselect,
    onreload,
    actions,
    menu,
    countdown,
    onrunheld,
  }: {
    request: LedgerRequest
    plan: PlanState
    workspace: string
    /** Go to an item's row: a progress segment or a needs part was pressed */
    onselect: (key: string) => void
    /** Read the request again: a note was written */
    onreload: () => void | Promise<void>
    actions?: Snippet
    /** Beside the state: the request's own menu */
    menu?: Snippet
    /** The page's review countdowns, anchored to its reads */
    countdown?: ReviewCountdown
    /** Open the run dialog for these held items: "Run now…" */
    onrunheld?: (keys: string[]) => void
  } = $props()

  let list = $state<ReturnType<typeof NoteList>>()
  let box = $state<HTMLElement>()
  /** Take an item's draft into the request's note box, about the item,
   * and bring the box into view */
  export async function takeNote(text: string, refs: LedgerNoteRef[]) {
    await list?.add({ text, refs })
    box?.scrollIntoView?.({ block: 'nearest' })
  }

  const stand = $derived(standing(request, plan))
  // The needs line, each part a way to the first item it counts
  const parts = $derived(needsParts(plan))
  const titleOf = (key: string) =>
    plan.live.find((state) => state.item.key === key)?.item.title ?? key
  // The agent's latest word: where an answer to a note, or "ready, not
  // run", is said, so the page does not hide it in Plan changes
  const said = $derived(agentSaid(request))
  const waiting = $derived(notesWaiting(request))
  const segments = $derived(
    plan.live.map((state) => ({
      key: state.item.key,
      title: state.item.title,
      display: state.display,
      word: CHIP[state.display].word,
    })),
  )
  const open = $derived(request.state === 'open')

  // The review banner: one for the request, worded by its most urgent
  // hold and by whether a session listens. Its digits tick, so it is not a
  // live region: the page announces a change of its state once
  const channel = $derived(listening(workspace))
  const hold = $derived(holdGroup(plan.held))
  const counting = $derived(
    plan.live.some((r) => r.review?.state === 'holding'),
  )
  $effect(() => {
    if (counting && countdown) return countdown.hold()
  })
  const left = $derived(
    hold
      ? (countdown?.left(hold.first.item.key) ??
          hold.first.review?.seconds_left ??
          0)
      : 0,
  )
  const banner = $derived(
    hold ? bannerText(hold, channel.listening, left) : null,
  )
  const runNow = $derived(hold ? runNowKeys(hold, channel.listening) : [])
</script>

<header class="reqhead" data-testid="req-head">
  <PageHeader
    title={request.title}
    secondary={request.id}
    back={{
      href: wsHref(workspace, 'requests'),
      label: SECTION_LABELS.ws.requests,
    }}
  >
    <StateTag value={request.state} />
    {#snippet actions()}{#if menu}<span class="menu">
          {@render menu()}
        </span>{/if}{/snippet}
  </PageHeader>

  <p class="standing">{stand.sentence}</p>
  {#if parts.length}
    <p class="needs">
      Needs you: {#each parts as part, i (part.reason)}{i
          ? ', '
          : ''}<TextButton
          title={`Go to ${titleOf(part.key)}`}
          onclick={() => onselect(part.key)}
        >
          {part.text}
        </TextButton>{/each}.
    </p>
  {/if}
  {#if said}
    <p class="said" title={said.why}>
      <span class="who">
        The agent, r{said.revision} ·
        <Time at={Date.parse(said.at) / 1000} mode="exact" title={said.why} />:
      </span>
      {said.why}
    </p>
  {/if}
  {#if segments.length}
    <RequestProgress {segments} {onselect} />
  {/if}
  <p class="figures num">
    <span>{formatSpent(request.spent_minutes)} spent</span>
    {#if open && request.remaining_minutes > 0}
      <span>{formatMinutes(request.remaining_minutes)} left</span>
    {/if}
    {#if waiting}
      <span>{waiting} {waiting === 1 ? 'note' : 'notes'} waiting</span>
    {/if}
  </p>

  <div class="actions">
    {#if actions}<div class="primary">{@render actions()}</div>{/if}
    <Button
      kind="tertiary"
      size="small"
      href={wsHref(workspace, 'jobs') + requestQuery(request.id)}
    >
      its jobs
    </Button>
    <Button
      kind="tertiary"
      size="small"
      href={wsHref(workspace, 'gallery') + requestQuery(request.id)}
    >
      its outputs
    </Button>
  </div>

  {#if banner}
    <Callout
      class="hold"
      kind="info"
      lowContrast
      fullWidth
      data-state={hold?.state}
      titleText={banner}
    >
      {#snippet actions()}
        {#if runNow.length && onrunheld}
          <NotificationActionButton onclick={() => onrunheld(runNow)}>
            Run now…
          </NotificationActionButton>
        {/if}
      {/snippet}
    </Callout>
  {/if}

  <div class="notebox" bind:this={box}>
    <NoteList
      bind:this={list}
      notes={request.notes}
      {request}
      item={null}
      {workspace}
      about="this request"
      pickItems
      ongo={onselect}
      onchanged={onreload}
    />
  </div>
</header>

<style>
  /* scrollIntoView lands below the sticky app header */
  .notebox {
    scroll-margin-top: 70px;
  }
  .reqhead {
    display: flex;
    flex-direction: column;
    gap: var(--cds-spacing-03);
    margin-bottom: var(--cds-spacing-05);
  }
  .reqhead :global(.pagehead) {
    margin-bottom: 0;
  }
  .menu {
    align-self: center;
  }
  p {
    margin: 0;
  }
  .standing {
    font-size: var(--cds-heading-03-font-size);
    margin-top: var(--cds-spacing-03);
  }
  .needs {
    font-size: var(--cds-body-compact-01-font-size);
    font-weight: 600;
  }
  /* The agent's latest word, three lines at most; Plan changes has it whole */
  .said {
    font-size: var(--cds-body-compact-01-font-size);
    max-width: 72ch;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  .said .who {
    color: var(--cds-text-secondary);
  }
  .figures {
    display: flex;
    flex-wrap: wrap;
    gap: 0 var(--cds-spacing-05);
    font-size: var(--cds-body-compact-01-font-size);
    color: var(--cds-text-secondary);
  }

  .actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-03);
    margin-bottom: var(--cds-spacing-03);
  }

  .primary {
    order: 1;
    margin-left: auto;
  }
  @container (max-width: 640px) {
    .primary {
      order: 0;
      flex-basis: 100%;
      margin-left: 0;
    }
    .primary :global(button) {
      width: 100%;
    }
  }
</style>
