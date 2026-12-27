<script lang="ts">
  import { Button } from '../kit/button'
  import { Toggle } from '../kit/toggle'
  import * as Table from '../kit/table'
  import Box from '../ui/Box.svelte'
  import IconButton from '../ui/IconButton.svelte'
  import SelectField from '../ui/SelectField.svelte'
  import ErrorLine from '../ui/ErrorLine.svelte'
  import Details from '../ui/Details.svelte'
  // A job's event log, read from GET /api/jobs/{id}/event-log rather than
  // the live stream. Its state is its own: the page's `events` - which the
  // Progress list, the flow view and its chips read - never sees these rows.
  // Collapsed by default, and nothing is fetched until it is first opened.
  import ChevronDown from '@lucide/svelte/icons/chevron-down'
  import ChevronRight from '@lucide/svelte/icons/chevron-right'
  import RefreshCw from '@lucide/svelte/icons/refresh-cw'
  import { onDestroy, tick, untrack } from 'svelte'
  import { ApiError } from '../api'
  import { onReconnect } from '../connection.svelte'
  import { formatCount, formatDuration } from '../format'
  import type { JobEvent } from '../types'
  import {
    EVENT_LOG_CAP,
    eventKind,
    eventSummary,
    fetchEventLog,
    type EventLogFetch,
  } from './eventLog'
  import { createReadSpacer } from './eventLogReader'

  let {
    jobId,
    live,
    pulse = 0,
  }: { jobId: string; live: boolean; pulse?: number } = $props()

  let open = $state(false)
  let loaded = $state(false)
  let loading = $state(false)
  let rows = $state<JobEvent[]>([])
  let lastSeq = $state(-1)
  let note = $state<string | null>(null)
  let capped = $state(false)
  let missing = $state(false)
  let error = $state<unknown>(null)
  let kind = $state('')
  let body = $state<HTMLDivElement | null>(null)
  // Follow new events: on for a live job. Only a scroll up by the user turns
  // it off; `lastTop` is where the log last stood, so the scrolls this
  // component makes (always to the bottom) never read as the user's.
  let follow = $state(untrack(() => live))
  let lastTop = 0
  // The user has set the toggle (or scrolled up): a job that starts later
  // no longer turns Follow on for them
  let touched = false
  // A refresh asked for while one was in flight: read once more after it
  let again = false
  let destroyed = false
  // A live job's reads start at least this far apart
  const READ_GAP_MS = 1000
  const spacer = createReadSpacer(READ_GAP_MS, () => {
    if (destroyed || missing) return
    if (loading) again = true
    else void load(lastSeq)
  })
  // A read that failed during an outage is read again when it ends
  const stopReconnect = onReconnect(() => {
    if (open && error && !loading) void load(lastSeq)
  })
  onDestroy(() => {
    destroyed = true
    spacer.cancel()
    stopReconnect()
  })

  // A job queued at page load that starts later: follow it, unless the
  // user has already chosen
  $effect(() => {
    if (live && !untrack(() => touched)) follow = true
  })

  function take(page: EventLogFetch, after: number) {
    rows = after < 0 ? page.events : [...rows, ...page.events]
    lastSeq = page.lastSeq
    note = page.note ?? note
    capped = page.capped
    loaded = true
  }

  // A live log is read from its tail: the rows a load or Refresh just
  // brought in are the newest, so bring them into view rather than
  // leaving them below the box's fold (#1499)
  async function showTail(id: string) {
    await tick()
    if (id !== jobId || !body) return
    body.scrollTop = body.scrollHeight
    lastTop = body.scrollTop
  }

  function scrolled() {
    if (!body) return
    // Content shrinking (a filter, a closed Details) clamps scrollTop to the
    // bottom on its own; only a move up that leaves the bottom is the user's
    const fromBottom = body.scrollHeight - body.clientHeight - body.scrollTop
    if (body.scrollTop < lastTop - 1 && fromBottom > 2) {
      follow = false
      touched = true
    }
    lastTop = body.scrollTop
  }

  function toggleFollow() {
    follow = !follow
    touched = true
    if (follow) showTail(jobId)
  }

  function failed(e: unknown) {
    if (e instanceof ApiError && e.status === 404) missing = true
    else error = e
    loaded = true
  }

  async function load(after: number) {
    const id = jobId
    loading = true
    error = null
    try {
      const page = await fetchEventLog(id, after, EVENT_LOG_CAP)
      if (id !== jobId) return
      take(page, after)
      if (follow && page.events.length) await showTail(id)
    } catch (e) {
      if (id === jobId) failed(e)
    } finally {
      if (id === jobId) loading = false
    }
    if (id === jobId) readAgain()
  }

  function readAgain() {
    if (!again) return
    again = false
    if (destroyed || missing) return
    // A job that ended takes its closing events at once; a live one waits
    // out the gap
    if (live) spacer.request()
    else void load(lastSeq)
  }

  // A live job's new events: the page already hears each one on its stream
  // (`pulse` counts them), so the log reads on from its last row on that
  // beat rather than on a poll of its own. Reads start at least a second
  // apart; beats inside that window, or while a read is out, fold into one
  // more read. Nothing runs once the job ends (the ended read below takes
  // the rest) or the page is left.
  $effect(() => {
    void pulse
    untrack(() => {
      if (!live || !open || !loaded || missing) return
      spacer.request()
    })
  })

  // The job ended while its log was loaded: Refresh goes with `live`, so
  // read the events that came after the last one shown, the failure among
  // them, rather than leave the log short of its end
  function endRead() {
    spacer.cancel()
    if (missing) return
    // A load still in flight (the first one too) reads once more after it
    if (loading) again = true
    else if (loaded) void load(lastSeq)
  }
  let wasLive = untrack(() => live)
  $effect(() => {
    const ended = wasLive && !live
    wasLive = live
    if (ended) untrack(endRead)
  })

  function toggle() {
    open = !open
    if (open && !loaded && !loading) load(-1)
  }

  const kinds = $derived([...new Set(rows.map(eventKind))].sort())
  const shown = $derived(
    kind ? rows.filter((event) => eventKind(event) === kind) : rows,
  )
  // Says how many rows the box holds, so rows past its fold are not
  // mistaken for rows that never came
  const count = $derived(
    rows.length
      ? (kind ? `${shown.length} of ` : '') +
          `${formatCount(rows.length)} events, seq ${rows[0].seq}–${rows[rows.length - 1].seq}`
      : '',
  )
</script>

<Box role="region" class="eventlog" aria-label="Event log">
  <div class="head">
    <h2>
      <Button
        variant="ghost"
        size="sm"
        class="-ml-2 text-sm aria-expanded:bg-transparent"
        onclick={toggle}
        aria-expanded={open}
        aria-controls="event-log-body"
      >
        {#if open}<ChevronDown />{:else}<ChevronRight />{/if}
        Event log
      </Button>
    </h2>
    {#if open && loaded && !missing && rows.length}
      <SelectField
        inline
        label="filter by kind"
        aria-label="filter by kind"
        bind:value={kind}
      >
        <option value="">all kinds</option>
        {#each kinds as k (k)}<option value={k}>{k}</option>{/each}
      </SelectField>
    {/if}
    {#if open && loaded && !missing}
      <Toggle
        variant="outline"
        size="sm"
        bind:pressed={() => follow, toggleFollow}
      >
        Follow new events
      </Toggle>
    {/if}
    {#if open && loaded && !missing && (live || error)}
      <IconButton
        icon={RefreshCw}
        title="fetch the events since the last one shown"
        onclick={() => load(lastSeq)}
        disabled={loading}
        label="Refresh event log"
      />
    {/if}
  </div>

  {#if open}
    <div id="event-log-body" bind:this={body} onscroll={scrolled}>
      {#if loading && !loaded}
        <p class="muted">Loading…</p>
      {:else if missing}
        <p class="muted">no event log for this job</p>
      {:else}
        {#if error}
          <ErrorLine {error} doing="read the log" />
          <Button variant="outline" size="sm" onclick={() => load(lastSeq)}>
            Retry
          </Button>
        {/if}
        {#if note}<p class="muted note">{note}</p>{/if}
        {#if count}<p class="muted count">{count}</p>{/if}
        {#if loaded && !rows.length && !error}
          <p class="muted">no events</p>
        {:else if shown.length}
          <Table.Root>
            <Table.Header>
              <Table.Row>
                <Table.Head>seq</Table.Head><Table.Head>
                  time
                </Table.Head><Table.Head>kind</Table.Head><Table.Head>
                  event
                </Table.Head>
              </Table.Row>
            </Table.Header>
            <Table.Body>
              {#each shown as event (event.seq)}
                {const said = $derived(eventSummary(event))}
                <Table.Row>
                  <Table.Cell class="num">{event.seq}</Table.Cell>
                  <Table.Cell class="num">
                    {typeof event.at === 'number'
                      ? '+' + formatDuration(event.at)
                      : ''}
                  </Table.Cell>
                  <!-- A row with no sentence of its own already says its event name as its text -->
                  <Table.Cell class="kind">
                    {said.text === event.event ? '' : eventKind(event)}
                  </Table.Cell>
                  <Table.Cell class="body">
                    <div class="said">
                      <span class="text" title={said.text}>{said.text}</span>
                      {#if said.data}
                        <div class="data">
                          <Details summary="Event data" detail={said.data} />
                        </div>
                      {/if}
                    </div>
                  </Table.Cell>
                </Table.Row>
              {/each}
            </Table.Body>
          </Table.Root>
        {/if}
        {#if capped}
          <p class="muted">
            showing the first {formatCount(rows.length)}; more on the server
          </p>
        {/if}
      {/if}
    </div>
  {/if}
</Box>

<style>
  .head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2) var(--space-4);
  }
  .head h2 {
    margin: 0;
  }
  .note {
    margin: var(--space-2) 0;
  }
  #event-log-body {
    margin-top: var(--space-2);
    max-height: 32rem;
    overflow: auto;
  }

  /* A row's text never widens the table, so a long payload (a memory
     reading) does not push the rows after it out of the box; the whole of
     it is in the title */

  .said {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0 var(--space-4);
  }
  .text {
    flex: 1;
    min-width: 0;
    display: block;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  /* Beside its line while shut, under it once open */
  .data:has(:global([aria-expanded='true'])) {
    flex-basis: 100%;
  }
  .count {
    margin: var(--space-2) 0;
  }
</style>
