<script lang="ts">
  import Notice from '../ui/Notice.svelte'
  import { Button } from '../kit/button'
  import * as Table from '../kit/table'
  import SelectField from '../ui/SelectField.svelte'
  import { Spinner } from '../kit/spinner'
  import ClipboardList from '@lucide/svelte/icons/clipboard-list'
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
  {#snippet actions()}<SelectField
      hideLabel
      label="show"
      bind:value={show.value}
      title="which requests to list"
    >
      <option value="open">open</option>
      <option value="all">all</option>
    </SelectField>{/snippet}
</PageHeader>

<LoadState
  of={list}
  label="requests"
  empty={!unreadable && ordered.length === 0}
>
  {#snippet emptyIcon()}<ClipboardList size={32} />{/snippet}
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
      <Button variant="ghost" size="sm" onclick={() => (show.value = 'all')}>
        show closed ({closed})
      </Button>
    </p>
  {:else}
    <div class="overflow-hidden rounded-lg border">
      <Table.Root aria-label="Requests">
        <Table.Header class="stacked bg-muted/50">
          <Table.Row>
            <Table.Head>
              <span class="sr-only">Pictures</span>
            </Table.Head>
            <Table.Head style="width: 32%">Request</Table.Head>
            <Table.Head>Now</Table.Head>
            <Table.Head>Done</Table.Head>
            <Table.Head>Time</Table.Head>
            <Table.Head>Last written</Table.Head>
          </Table.Row>
        </Table.Header>
        <Table.Body onclick={rowClick}>
          {#each visible as req (req.id)}
            {const line = $derived(attention(req))}
            <Table.Row
              class={[
                'requestrow',
                line.live && 'row-live',
                list.changed.has(req.id) && 'row-changed',
              ]
                .filter(Boolean)
                .join(' ')}
              data-testid="request-row"
            >
              <Table.Cell class="c-cover">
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
              </Table.Cell>
              <Table.Cell>
                <div class="namecol">
                  <a
                    class="title font-medium hover:underline"
                    href={wsHref(name, 'requests', req.id)}
                  >
                    {req.title}
                  </a>
                  <div class="idline">
                    <code>{req.id}</code>
                    <StateTag value={req.state} />
                    {#if req.close_proposed}<CloseProposedTag />{/if}
                  </div>
                </div>
              </Table.Cell>
              <Table.Cell>
                <span class="attention {line.kind}">
                  {#if line.kind === 'running'}
                    <span class="running" aria-hidden="true">
                      <Spinner aria-label={undefined} role={undefined} />
                    </span>
                  {/if}
                  {line.text}
                </span>
              </Table.Cell>
              <Table.Cell>
                <div class="progress">
                  <RequestProgress bands={summaryBands(req)} mini />
                  <span class="num" title="items done, of those in the plan">
                    {doneFigure(req)}
                  </span>
                </div>
              </Table.Cell>
              <Table.Cell>
                <div class="figures num muted">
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
              </Table.Cell>
              <Table.Cell>
                <span class="updated num muted" title="last written">
                  {#if req.updated_at}{const at = $derived(
                      Date.parse(req.updated_at) / 1000,
                    )}<Time
                      {at}
                      label="changed"
                      title={writtenTitle(at)}
                    />{/if}
                </span>
              </Table.Cell>
            </Table.Row>
          {/each}
        </Table.Body>
      </Table.Root>
    </div>
  {/if}
</LoadState>

<style>
  .cover {
    display: flex;
    gap: var(--space-1);
  }
  .namecol {
    overflow-wrap: anywhere;
  }
  .idline {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0 var(--space-2);
  }
  .none,
  .attention,
  .progress {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .attention {
    color: var(--foreground);
  }
  .attention.failed {
    color: var(--destructive);
  }
  .attention.failed,
  .attention.idle,
  .attention.needs {
    font-weight: 500;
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
      border-bottom: 1px solid var(--border);
    }
    :global(tr.requestrow > td) {
      grid-column: 2;
      height: auto;
      border: 0;
      padding-block: var(--space-1);
    }
    :global(tr.requestrow > .c-cover) {
      grid-column: 1;
      grid-row: 1 / span 5;
    }
    .figures {
      flex-direction: row;
      flex-wrap: wrap;
      gap: 0 var(--space-3);
    }
    .cover {
      flex-direction: column;
    }
  }
</style>
