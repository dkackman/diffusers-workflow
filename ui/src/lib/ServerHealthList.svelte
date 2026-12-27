<script lang="ts">
  import {
    DescriptionList,
    DescriptionListItem,
  } from 'carbon-components-svelte'
  import { cardReadings } from './cardMemory'
  import CardMemoryList from './CardMemoryList.svelte'
  import { connection } from './connection.svelte'
  import WorkerList from './WorkerList.svelte'

  // The server status rows, one set for the header's popover and the Server
  // page. They read `connection` (connection.svelte.ts), so the two cannot
  // disagree: the worker row speaks only when a health reading exists
  let { onnavigate }: { onnavigate?: () => void } = $props()

  const health = $derived(connection.health)
  const cards = $derived(cardReadings(connection.memory))
  const silent = $derived(
    connection.state === 'offline' || connection.state === 'locked',
  )
</script>

<DescriptionList layout="horizontal">
  <DescriptionListItem term="Server">
    {#if connection.state === 'offline'}
      <span class="bad">unreachable</span>
    {:else if connection.state === 'locked'}
      <span class="warn">needs the API token</span>
    {:else if health}
      {health.status}{#if health.version}&nbsp;· v{health.version}{/if}
    {:else}
      <span class="muted">checking…</span>
    {/if}
  </DescriptionListItem>

  <DescriptionListItem
    term={(health?.workers.length ?? 0) > 1 ? 'Workers' : 'Worker'}
  >
    {#if health?.workers.length}
      <WorkerList workers={health.workers} {onnavigate} />
    {/if}
    {#if health && !health.worker_alive && !silent}
      <span class="muted">not started — spawns with the first job</span>
    {/if}
  </DescriptionListItem>

  <DescriptionListItem term="Queue">
    {health?.queued ?? 0} queued
  </DescriptionListItem>

  <DescriptionListItem term="Memory">
    <CardMemoryList {cards} />
  </DescriptionListItem>
</DescriptionList>
