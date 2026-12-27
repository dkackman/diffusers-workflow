<script lang="ts">
  import { Link, Select, SelectItem, Tag } from 'carbon-components-svelte'
  import { api } from '../api'
  import { formatRequestFilter, parseRequestFilter } from '../requestFilter'
  import { hashState } from '../router.svelte'
  import { wsHref } from '../routes'
  import { resource } from '../resource.svelte'
  import { untrack } from 'svelte'
  import { workspace as current } from '../workspace.svelte'

  // The request filter of the Gallery and the Jobs page: `req=<id>` in the
  // hash narrows the page to that requests-ledger request's runs,
  // `req=<id>/<item>` to one item's (the page asks the server, reading
  // `request` and `item`). With no request chosen it offers a picker of
  // `workspace`'s requests (the current one unless the page pins another),
  // hidden when there are none, the call fails or it is not `pickable`;
  // picking one clears any item.
  let {
    request = $bindable(''),
    item = $bindable(''),
    workspace = '',
    pickable = true,
  }: {
    request: string
    item: string
    workspace?: string
    pickable?: boolean
  } = $props()
  const ws = $derived(workspace || current.current)

  const req = hashState('req', '')
  const fromHash = () => {
    const parsed = parseRequestFilter(req.value)
    request = parsed.request
    item = parsed.request ? parsed.item : ''
  }
  // Read at init, so the page's first listing already asks for it
  fromHash()
  // One effect for both directions, so which side moved is not left to the
  // order of two: a new hash is read into the props, and otherwise a change
  // of the props (a pick, or the page clearing its filters) is written out
  let seen = req.value
  $effect(() => {
    const hash = req.value
    const bound = formatRequestFilter({ request, item })
    untrack(() => {
      if (hash !== seen) fromHash()
      else if (bound !== hash) req.value = bound
      seen = req.value
    })
  })

  // The picker is a convenience, so a failed read hides it rather than
  // showing an error; a request an agent writes shows within one feed interval
  const list = resource(() => api.listRequests(ws), {
    watch: ['requests'],
    workspace: () => ws,
  })
  const requests = $derived(list.data?.requests ?? [])
  const title = $derived(requests.find((r) => r.id === request)?.title)
</script>

{#if request}
  <Tag
    filter
    size="md"
    title="remove the request filter"
    aria-label="remove the request filter"
    data-testid="req-filter"
    on:close={() => {
      request = ''
      item = ''
    }}
  >
    <Link
      inline
      href={wsHref(ws, 'requests', request)}
      title={`${request} - open this request`}
    >
      {#if title}request: {title}{:else}request: <code>{request}</code>{/if}
      {#if item}
        › <code>{item}</code>{/if}
    </Link>
  </Tag>
{:else if pickable && requests.length}
  <Select
    hideLabel
    labelText="filter by request"
    size="sm"
    bind:selected={request}
    title="show only the jobs made for one request"
  >
    <SelectItem value="" text="all requests" />
    {#each requests as r (r.id)}
      <SelectItem value={r.id} text={r.title || r.id} />
    {/each}
  </Select>
{/if}
