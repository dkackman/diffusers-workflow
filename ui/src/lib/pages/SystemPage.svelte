<script lang="ts">
  import { api } from '../api'
  import CachesPanel from '../CachesPanel.svelte'
  import {
    CopyButton,
    DescriptionList,
    DescriptionListItem,
  } from 'carbon-components-svelte'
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
    <DescriptionList layout="horizontal">
      <DescriptionListItem term="Hostname">{info.hostname}</DescriptionListItem>
      <DescriptionListItem term="Version">{info.version}</DescriptionListItem>
      <DescriptionListItem term="Device">{info.device}</DescriptionListItem>
    </DescriptionList>
  </Panel>

  <Panel title="Software">
    <SoftwareVersions />
  </Panel>

  <Panel title="Runtime" class="runtime">
    {#snippet aside()}<CopyButton
        size="sm"
        kind="ghost"
        text={runtimeText(info)}
        iconDescription="copy the runtime versions"
      />{/snippet}
    <DescriptionList layout="horizontal">
      {#each runtimeRows(info.runtime) as row (row.name)}
        <DescriptionListItem term={row.name}>
          {#if row.value != null}
            <code>{row.value}</code>
          {:else}
            <span class="muted">{row.absent}</span>
          {/if}
        </DescriptionListItem>
      {/each}
    </DescriptionList>
  </Panel>

  <Panel title="Directories">
    <DescriptionList layout="horizontal">
      <DescriptionListItem term="Workspace">
        {#if info.directories.workspace}
          <code>{info.directories.workspace}</code>
        {:else}
          <span class="muted">none — directories set individually</span>
        {/if}
      </DescriptionListItem>
      <DescriptionListItem term="Workflows">
        <code>{info.directories.workflows}</code>
      </DescriptionListItem>
      <DescriptionListItem term="Outputs">
        <code>{info.directories.outputs}</code>
      </DescriptionListItem>
      <DescriptionListItem term="Prompts">
        {#if info.directories.prompts}
          <code>{info.directories.prompts}</code>
        {:else}
          <span class="muted">none configured</span>
        {/if}
      </DescriptionListItem>
      <DescriptionListItem term="Assets">
        {#if info.directories.assets}
          <code>{info.directories.assets}</code>
        {:else}
          <span class="muted">none configured</span>
        {/if}
      </DescriptionListItem>
    </DescriptionList>
  </Panel>

  <Panel title="Storage">
    <DescriptionList layout="horizontal">
      <DescriptionListItem term="Job history">
        {jobHistoryLine(info.storage)}
      </DescriptionListItem>
      <DescriptionListItem term="Logs">
        {logsLine(info.storage)}
      </DescriptionListItem>
    </DescriptionList>
  </Panel>

  <CachesPanel />
{/if}
