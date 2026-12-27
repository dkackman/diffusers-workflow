<script lang="ts">
  import Notice from '../ui/Notice.svelte'
  import { api } from '../api'
  import {
    CodeSnippet,
    CopyButton,
    DescriptionList,
    DescriptionListItem,
    Link,
    RadioButton,
    Select,
    SelectItem,
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow,
  } from 'carbon-components-svelte'
  import { resource } from '../resource.svelte'
  import { serverAddress } from '../serverAddress.svelte'
  import Panel from '../Panel.svelte'
  import LoadState from '../ui/LoadState.svelte'
  import PageHeader from '../ui/PageHeader.svelte'
  import {
    addressLabel,
    bindSnippet,
    browserUrl,
    isUnauthenticatedPublicBind,
    mcpAddCommandAt,
    mcpUrlAt,
    REMOTE_GUIDE,
  } from '../serverinfo'
  import type { ServerInfo } from '../types'

  // Static while the server runs; a reconnect or an accepted token raises
  // the epoch, which reads it again, so the page recovers on its own
  const read = resource(() => api.server(), { watch: [] })
  const info = $derived<ServerInfo | null>(read.data ?? null)
  const where = serverAddress(() => info)
  const { addresses, loopback, proxied, origin, base } = $derived(where)
  const address = $derived(where.address)
  const port = $derived(info?.port ?? 0)
  const mcpPath = $derived(info?.mcp.path ?? '/mcp')
</script>

<PageHeader title="Connect" />

<LoadState of={read} label="the server details" />

{#if info}
  <Panel title="Binding">
    <DescriptionList layout="horizontal">
      <DescriptionListItem term="Bind host">
        <code>{info.bind_host}</code>
      </DescriptionListItem>
      <DescriptionListItem term="Port">
        <code>{info.port}</code>
      </DescriptionListItem>
      <DescriptionListItem term="Wildcard">
        {info.wildcard_bind ? 'yes' : 'no'}
      </DescriptionListItem>
    </DescriptionList>
    <p class="muted note">
      {#if info.wildcard_bind}
        A wildcard bind is reachable on every address listed below.
      {:else if proxied}
        You reach this server through a tunnel or proxy; keep it bound to {info.bind_host}.
      {:else if loopback}
        A loopback bind is reachable only from this machine.
      {:else}
        This server answers on {info.bind_host} only.
      {/if}
    </p>
  </Panel>

  <Panel title="Addresses">
    {#if proxied}
      <p class="muted">
        You reached this server at <code>{origin}</code>, through a proxy or
        tunnel.
      </p>
    {:else if loopback}
      <p class="muted">
        This server is bound to {info.bind_host}, so only this machine can reach
        it.
      </p>
    {:else if addresses.length === 0}
      <p class="muted">
        No non-loopback address — this machine is reachable only from itself.
      </p>
    {:else}
      <Table size="short" class="addresses">
        <TableHead>
          <TableRow>
            <TableHeader></TableHeader>
            <TableHeader>address</TableHeader>
            <TableHeader>family</TableHeader>
            <TableHeader>interface</TableHeader>
            <TableHeader>url</TableHeader>
            <TableHeader></TableHeader>
          </TableRow>
        </TableHead>
        <TableBody>
          {#each addresses as entry (entry.address)}
            <TableRow class={{ chosen: entry.address === address }}>
              <TableCell>
                <RadioButton
                  hideLabel
                  labelText="use {addressLabel(entry)} in the snippets below"
                  name="address"
                  value={entry.address}
                  checked={entry.address === address}
                  on:change={() => (where.selected = entry.address)}
                />
              </TableCell>
              <TableCell><code>{entry.address}</code></TableCell>
              <TableCell class="muted">{entry.family}</TableCell>
              <TableCell class="muted">{entry.interface}</TableCell>
              <TableCell>
                <code>{browserUrl(entry.address, port)}</code>
              </TableCell>
              <TableCell>
                <CopyButton
                  size="sm"
                  kind="ghost"
                  text={browserUrl(entry.address, port)}
                  iconDescription="copy {browserUrl(entry.address, port)}"
                />
              </TableCell>
            </TableRow>
          {/each}
        </TableBody>
      </Table>
    {/if}
  </Panel>

  <Panel title="Authentication">
    <DescriptionList layout="horizontal">
      <DescriptionListItem term="Token required">
        {info.auth_required ? 'yes' : 'no'}
      </DescriptionListItem>
    </DescriptionList>
    {#if isUnauthenticatedPublicBind(info)}
      <Notice
        kind="warning"
        title="No token is set"
        subtitle="This server is bound beyond loopback: anyone who can reach this address can run workflows on this GPU."
      />
    {:else if info.auth_required}
      <p class="muted note">
        The token is never displayed here. It lives in the server's environment;
        the browser keeps its own copy in <code>localStorage</code>.
      </p>
    {/if}
  </Panel>

  <Panel title="MCP">
    {#if info.mcp.mounted}
      <DescriptionList layout="horizontal">
        <DescriptionListItem term="Mounted">yes</DescriptionListItem>
        <DescriptionListItem term="Path">
          <code>{info.mcp.path}</code>
        </DescriptionListItem>
        {#if base}
          <DescriptionListItem term="Endpoint">
            <code>{mcpUrlAt(base, mcpPath)}</code>
            <CopyButton
              size="sm"
              kind="ghost"
              text={mcpUrlAt(base, mcpPath)}
              iconDescription="copy the MCP endpoint URL"
            />
          </DescriptionListItem>
        {/if}
      </DescriptionList>
    {:else}
      <p class="muted">
        Not mounted. Restart the server with --mcp (<code>
          python -m dw.serve --mcp
        </code>) to serve the MCP tools at <code>{info.mcp.path}</code>.
      </p>
    {/if}
  </Panel>

  <Panel title="Connect from another machine">
    {#if loopback && !proxied}
      <p class="muted">
        Only this machine can reach this server. To use it from another, restart
        it bound to the network, with a token:
      </p>
      <CodeSnippet
        type="single"
        fullWidth
        code={bindSnippet()}
        copyButtonDescription="copy the restart command"
      />
      <p class="muted note">
        Reaching it through ssh -L is the safer way: see
        <Link
          inline
          href={REMOTE_GUIDE}
          target="_blank"
          rel="noopener noreferrer"
        >
          How to use dw from another machine
        </Link>
      </p>
    {:else if !base}
      <p class="muted">
        No network address to build a URL from — nothing outside this machine
        can reach it.
      </p>
    {:else}
      {#if !proxied && addresses.length > 1}
        <Select
          labelText="Address"
          size="sm"
          bind:selected={() => address, (to) => (where.selected = to)}
        >
          {#each addresses as entry (entry.address)}
            <SelectItem value={entry.address} text={addressLabel(entry)} />
          {/each}
        </Select>
      {/if}

      <h3>Browser</h3>
      <CodeSnippet
        type="single"
        fullWidth
        code={base}
        copyButtonDescription="copy the browser URL"
      />
      {#if info.auth_required}
        <p class="muted note">
          Paste the token once via the key icon; it is kept in that browser.
        </p>
      {/if}

      <h3>Claude Code</h3>
      {#if info.mcp.mounted}
        <CodeSnippet
          type="single"
          fullWidth
          code={mcpAddCommandAt(base, mcpPath, info.auth_required)}
          copyButtonDescription="copy the claude mcp add command"
        />
        {#if info.auth_required}
          <p class="muted note">
            Replace <code>&lt;token&gt;</code> with the server's API token.
          </p>
        {/if}
      {:else}
        <p class="muted">
          The MCP endpoint is not mounted, so there is no command to run yet.
          Restart the server with --mcp.
        </p>
      {/if}
    {/if}
  </Panel>
{/if}

<style>
  /* Scrolls in its own frame on a phone rather than breaking an address */
  :global(.addresses) {
    min-width: 40rem;
  }
  h3 {
    margin: var(--cds-spacing-05) 0 var(--cds-spacing-03);
  }
  .note {
    margin-top: var(--cds-spacing-03);
    max-width: 80ch;
  }
</style>
