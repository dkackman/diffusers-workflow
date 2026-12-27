<script lang="ts">
  import { api } from '../api'
  import CachesPanel from '../CachesPanel.svelte'
  import CopyButton from '../ui/CopyButton.svelte'
  import Fact from '../ui/Fact.svelte'
  import Facts from '../ui/Facts.svelte'
  import SoftwareVersions from '../SoftwareVersions.svelte'
  import { resource } from '../resource.svelte'
  import Panel from '../Panel.svelte'
  import LoadState from '../ui/LoadState.svelte'
  import PageHeader from '../ui/PageHeader.svelte'
  import {
    jobHistoryLine,
    logsLine,
    runtimeRows,
    runtimeText,
  } from '../serverinfo'
  import type { ServerInfo } from '../types'

  // Static while the server runs; a reconnect or an accepted token raises
  // the epoch, which reads it again, so the page recovers on its own
  const read = resource(() => api.server(), { watch: [] })
  const info = $derived<ServerInfo | null>(read.data ?? null)
</script>

<PageHeader title="System" />

<LoadState of={read} label="the server details" />

{#if info}
  <Panel title="Server">
    <Facts>
      <Fact term="Hostname">{info.hostname}</Fact>
      <Fact term="Version">{info.version}</Fact>
      <Fact term="Device">{info.device}</Fact>
    </Facts>
  </Panel>

  <Panel title="Software">
    <SoftwareVersions />
  </Panel>

  <Panel title="Runtime" class="runtime">
    {#snippet aside()}<CopyButton
        text={runtimeText(info)}
        label="copy the runtime versions"
      />{/snippet}
    <Facts>
      {#each runtimeRows(info.runtime) as row (row.name)}
        <Fact term={row.name}>
          {#if row.value != null}
            <code>{row.value}</code>
          {:else}
            <span class="muted">{row.absent}</span>
          {/if}
        </Fact>
      {/each}
    </Facts>
  </Panel>

  <Panel title="Directories">
    <Facts>
      <Fact term="Workspace">
        {#if info.directories.workspace}
          <code>{info.directories.workspace}</code>
        {:else}
          <span class="muted">none — directories set individually</span>
        {/if}
      </Fact>
      <Fact term="Workflows">
        <code>{info.directories.workflows}</code>
      </Fact>
      <Fact term="Outputs">
        <code>{info.directories.outputs}</code>
      </Fact>
      <Fact term="Prompts">
        {#if info.directories.prompts}
          <code>{info.directories.prompts}</code>
        {:else}
          <span class="muted">none configured</span>
        {/if}
      </Fact>
      <Fact term="Assets">
        {#if info.directories.assets}
          <code>{info.directories.assets}</code>
        {:else}
          <span class="muted">none configured</span>
        {/if}
      </Fact>
    </Facts>
  </Panel>

  <Panel title="Storage">
    <Facts>
      <Fact term="Job history">
        {jobHistoryLine(info.storage)}
      </Fact>
      <Fact term="Logs">
        {logsLine(info.storage)}
      </Fact>
    </Facts>
  </Panel>

  <CachesPanel />
{/if}
