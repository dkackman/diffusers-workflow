<script lang="ts">
  import Notice from '../ui/Notice.svelte'
  import { api } from '../api'
  import * as RadioGroup from '../kit/radio-group'
  import * as Table from '../kit/table'
  import CodeBox from '../ui/CodeBox.svelte'
  import CopyButton from '../ui/CopyButton.svelte'
  import Fact from '../ui/Fact.svelte'
  import Facts from '../ui/Facts.svelte'
  import SelectField from '../ui/SelectField.svelte'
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
    <Facts>
      <Fact term="Bind host">
        <code>{info.bind_host}</code>
      </Fact>
      <Fact term="Port">
        <code>{info.port}</code>
      </Fact>
      <Fact term="Wildcard">
        {info.wildcard_bind ? 'yes' : 'no'}
      </Fact>
    </Facts>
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
      <RadioGroup.Root
        value={address}
        aria-label="address the snippets below use"
        onValueChange={(to) => (where.selected = to)}
      >
        <Table.Root class="addresses">
          <Table.Header>
            <Table.Row>
              <Table.Head></Table.Head>
              <Table.Head>address</Table.Head>
              <Table.Head>family</Table.Head>
              <Table.Head>interface</Table.Head>
              <Table.Head>url</Table.Head>
              <Table.Head></Table.Head>
            </Table.Row>
          </Table.Header>
          <Table.Body>
            {#each addresses as entry (entry.address)}
              <Table.Row class={{ chosen: entry.address === address }}>
                <Table.Cell>
                  <RadioGroup.Item
                    value={entry.address}
                    aria-label="use {addressLabel(entry)} in the snippets below"
                  />
                </Table.Cell>
                <Table.Cell><code>{entry.address}</code></Table.Cell>
                <Table.Cell class="muted">{entry.family}</Table.Cell>
                <Table.Cell class="muted">{entry.interface}</Table.Cell>
                <Table.Cell>
                  <code>{browserUrl(entry.address, port)}</code>
                </Table.Cell>
                <Table.Cell>
                  <CopyButton
                    text={browserUrl(entry.address, port)}
                    label="copy {browserUrl(entry.address, port)}"
                  />
                </Table.Cell>
              </Table.Row>
            {/each}
          </Table.Body>
        </Table.Root>
      </RadioGroup.Root>
    {/if}
  </Panel>

  <Panel title="Authentication">
    <Facts>
      <Fact term="Token required">
        {info.auth_required ? 'yes' : 'no'}
      </Fact>
    </Facts>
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
      <Facts>
        <Fact term="Mounted">yes</Fact>
        <Fact term="Path">
          <code>{info.mcp.path}</code>
        </Fact>
        {#if base}
          <Fact term="Endpoint">
            <code>{mcpUrlAt(base, mcpPath)}</code>
            <CopyButton
              text={mcpUrlAt(base, mcpPath)}
              label="copy the MCP endpoint URL"
            />
          </Fact>
        {/if}
      </Facts>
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
      <CodeBox code={bindSnippet()} copyLabel="copy the restart command" />
      <p class="muted note">
        Reaching it through ssh -L is the safer way: see
        <a
          class="link"
          href={REMOTE_GUIDE}
          target="_blank"
          rel="noopener noreferrer"
        >
          How to use dw from another machine
        </a>
      </p>
    {:else if !base}
      <p class="muted">
        No network address to build a URL from — nothing outside this machine
        can reach it.
      </p>
    {:else}
      {#if !proxied && addresses.length > 1}
        <SelectField
          label="Address"
          bind:value={() => address, (to) => (where.selected = to)}
        >
          {#each addresses as entry (entry.address)}
            <option value={entry.address}>{addressLabel(entry)}</option>
          {/each}
        </SelectField>
      {/if}

      <h3>Browser</h3>
      <CodeBox code={base} copyLabel="copy the browser URL" />
      {#if info.auth_required}
        <p class="muted note">
          Paste the token once via the key icon; it is kept in that browser.
        </p>
      {/if}

      <h3>Claude Code</h3>
      {#if info.mcp.mounted}
        <CodeBox
          code={mcpAddCommandAt(base, mcpPath, info.auth_required)}
          copyLabel="copy the claude mcp add command"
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
    margin: var(--space-4) 0 var(--space-2);
  }
  .note {
    margin-top: var(--space-2);
    max-width: 80ch;
  }
</style>
