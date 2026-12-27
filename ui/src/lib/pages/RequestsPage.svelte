<script lang="ts">
  import Notice from '../ui/Notice.svelte'
  import {
    Button,
    Link,
    Loading,
    Select,
    SelectItem,
    Table,
    TableBody,
    TableCell,
    TableContainer,
    TableHead,
    TableHeader,
    TableRow,
  } from 'carbon-components-svelte'
  import Task from 'carbon-icons-svelte/lib/Task.svelte'
  import { api } from '../api'
  import { resource } from '../resource.svelte'
  import LoadState from '../ui/LoadState.svelte'
  import PageHeader from '../ui/PageHeader.svelte'
  import { rowClick } from './rowClick'
  import ItemProof from '../request/ItemProof.svelte'
  import RequestProgress from '../request/RequestProgress.svelte'
  import StateTag from '../request/StateTag.svelte'
  import CloseProposedTag from '../request/CloseProposedTag.svelte'
  import {
    attention,
    doneFigure,
    notesWaiting,
    orderRequests,
    summaryBands,
  } from '../request/attention'
  import { formatExact, formatMinutes, formatSpent } from '../format'
  import Time from '../ui/Time.svelte'
  import { hashState } from '../router.svelte'
  import { wsHref } from '../routes'
  import { workspace } from '../workspace.svelte'

  const name = $derived(workspace.current)

  // Open requests are what the page is for; `show=all` in the hash's query
  // brings the closed ones back, and survives opening one and coming back
  const show = hashState('show', 'open', {
    parse: (raw) => (raw === 'all' ? 'all' : 'open'),
    format: (value) => value,
  })

  // A request an agent writes shows within one feed interval, marked
  const list = resource(() => api.listRequests(workspace.current), {
    watch: ['requests'],
    rows: (data) => data.requests.map((req) => [req.id, req]),
  })
  // Why requests.json could not be read, when it is there and is no ledger
  const unreadable = $derived(list.data?.unreadable ?? null)

  const ordered = $derived(orderRequests(list.data?.requests ?? []))
  const open = $derived(ordered.filter((req) => req.state === 'open'))
  const visible = $derived(show.value === 'all' ? ordered : open)
  const closed = $derived(ordered.length - open.length)
  // The row's hover says what its time is, then the time to the second
  const writtenTitle = (at: number) =>
    Number.isFinite(at) ? `last written ${formatExact(at)}` : 'last written'
</script>

<PageHeader title="Requests">
  {#snippet actions()}<Select
      hideLabel
      labelText="show"
      size="sm"
      bind:selected={show.value}
      title="which requests to list"
    >
      <SelectItem value="open" text="open" />
      <SelectItem value="all" text="all" />
    </Select>{/snippet}
</PageHeader>

<LoadState
  of={list}
  label="requests"
  empty={!unreadable && ordered.length === 0}
>
  {#snippet emptyIcon()}<Task size={32} />{/snippet}
  {#snippet emptyText()}No requests in this workspace yet. One appears when you
    ask your agent for something and it writes its plan here.{/snippet}
  {#if unreadable}
    <Notice
      kind="error"
      role="alert"
      title="This workspace's requests file could not be read: {unreadable}"
    />
  {:else if visible.length === 0}
    <p class="none muted">
      No open requests.
      <Button kind="ghost" size="small" onclick={() => (show.value = 'all')}>
        show closed ({closed})
      </Button>
    </p>
  {:else}
    <TableContainer>
      <Table aria-label="Requests">
        <TableHead class="stacked">
          <TableRow>
            <TableHeader>
              <span class="bx--visually-hidden">Pictures</span>
            </TableHeader>
            <TableHeader style="width: 32%">Request</TableHeader>
            <TableHeader>Now</TableHeader>
            <TableHeader>Done</TableHeader>
            <TableHeader>Time</TableHeader>
            <TableHeader>Last written</TableHeader>
          </TableRow>
        </TableHead>
        <TableBody onclick={rowClick}>
          {#each visible as req (req.id)}
            {const line = $derived(attention(req))}
            <TableRow
              class={[
                'requestrow',
                line.live && 'row-live',
                list.changed.has(req.id) && 'row-changed',
              ]
                .filter(Boolean)
                .join(' ')}
              data-testid="request-row"
            >
              <TableCell class="c-cover">
                <div class="cover">
                  {#each req.cover as output, i (i)}
                    <ItemProof
                      {output}
                      state="done"
                      workspace={name}
                      alt=""
                      size="cover"
                    />
                  {/each}
                </div>
              </TableCell>
              <TableCell>
                <div class="namecol">
                  <Link class="title" href={wsHref(name, 'requests', req.id)}>
                    {req.title}
                  </Link>
                  <div class="idline">
                    <code>{req.id}</code>
                    <StateTag value={req.state} />
                    {#if req.close_proposed}<CloseProposedTag />{/if}
                  </div>
                </div>
              </TableCell>
              <TableCell>
                <span class="attention {line.kind}">
                  {#if line.kind === 'running'}
                    <span class="running" aria-hidden="true">
                      <Loading small withOverlay={false} description="" />
                    </span>
                  {/if}
                  {line.text}
                </span>
              </TableCell>
              <TableCell>
                <div class="progress">
                  <RequestProgress bands={summaryBands(req)} mini />
                  <span class="num" title="items done, of those in the plan">
                    {doneFigure(req)}
                  </span>
                </div>
              </TableCell>
              <TableCell>
                <div class="figures num">
                  {#if notesWaiting(req) > 0}
                    <span>
                      {notesWaiting(req)}
                      {notesWaiting(req) === 1 ? 'note' : 'notes'} waiting for the
                      agent
                    </span>
                  {/if}
                  <span>{formatSpent(req.spent_minutes)} spent</span>
                  {#if req.state === 'open' && req.remaining_minutes > 0}
                    <span>{formatMinutes(req.remaining_minutes)} left</span>
                  {/if}
                </div>
              </TableCell>
              <TableCell>
                <span class="updated num" title="last written">
                  {#if req.updated_at}{const at = $derived(
                      Date.parse(req.updated_at) / 1000,
                    )}<Time
                      {at}
                      label="changed"
                      title={writtenTitle(at)}
                    />{/if}
                </span>
              </TableCell>
            </TableRow>
          {/each}
        </TableBody>
      </Table>
    </TableContainer>
  {/if}
</LoadState>

<style>
  .cover {
    display: flex;
    gap: var(--cds-spacing-02);
    margin-block: var(--cds-spacing-03);
  }
  .namecol {
    margin-block: var(--cds-spacing-03);
    overflow-wrap: anywhere;
  }
  .idline {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0 var(--cds-spacing-03);
  }
  .none,
  .attention,
  .progress {
    display: flex;
    align-items: center;
    gap: var(--cds-spacing-03);
  }
  .attention {
    color: var(--cds-text-primary);
  }
  .attention.failed {
    color: var(--cds-text-error);
  }
  .attention.failed,
  .attention.idle,
  .attention.needs {
    font-weight: 600;
  }
  .figures {
    display: flex;
    flex-direction: column;
  }
  /* A phone has no room for six columns: the row's cells stack beside its
     pictures */
  @media (max-width: 671px) {
    :global(thead.stacked) {
      display: none;
    }
    :global(tr.requestrow) {
      display: grid;
      grid-template-columns: auto minmax(0, 1fr);
      height: auto;
      border-bottom: 1px solid var(--cds-border-subtle);
    }
    :global(tr.requestrow > td) {
      grid-column: 2;
      height: auto;
      border: 0;
    }
    :global(tr.requestrow > .c-cover) {
      grid-column: 1;
      grid-row: 1 / span 5;
    }
    .cover {
      flex-direction: column;
    }
  }
</style>
