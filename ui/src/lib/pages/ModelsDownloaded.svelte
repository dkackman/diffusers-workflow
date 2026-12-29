<script lang="ts">
  import { repoIdHint } from '../repoId'
  import type { Resource } from '../resource.svelte'
  import ActiveDownloads from '../ActiveDownloads.svelte'
  import LoadState from '../ui/LoadState.svelte'
  import { formatBytes, gbFromBytes } from '../format'
  import Time from '../ui/Time.svelte'
  import ChevronDown from '@lucide/svelte/icons/chevron-down'
  import ChevronRight from '@lucide/svelte/icons/chevron-right'
  import Download from '@lucide/svelte/icons/download'
  import ExternalLink from '@lucide/svelte/icons/external-link'
  import Trash2 from '@lucide/svelte/icons/trash-2'
  import { api } from '../api'
  import { action } from '../action.svelte'
  import { modelDeleteConfirm } from '../destructive'
  import { Button } from '../kit/button'
  import * as Table from '../kit/table'
  import { Badge } from '../kit/badge'
  import CopyButton from '../ui/CopyButton.svelte'
  import IconButton from '../ui/IconButton.svelte'
  import TextField from '../ui/TextField.svelte'
  import LastUsedCell, { LAST_USED_TIP } from '../LastUsedCell.svelte'
  import type { ModelCache, ModelRepo } from '../types'

  // The hub cache is the shell's one read (ModelsPage): its header and the tab
  // count show the same copy this table does
  let { cacheRead }: { cacheRead: Resource<ModelCache> } = $props()

  let expanded = $state<Record<string, boolean>>({})
  let repoInput = $state('')
  const repoHint = $derived(repoIdHint(repoInput))

  const cache = $derived(cacheRead.data ?? null)
  let downloads: ActiveDownloads | undefined = $state()
  const startDownload = action(
    async (repo: string) => {
      await api.startDownload(repo)
      repoInput = ''
      // Show the new download now, not at the next feed change
      await downloads?.refresh()
    },
    { doing: (repo) => `download ${repo}` },
  )

  const remove = action(
    async (repo: ModelRepo) => {
      await api.deleteModel(repo.repo_id)
      await cacheRead.reload()
    },
    {
      doing: (repo) => `delete ${repo.repo_id}`,
      confirm: (repo) =>
        modelDeleteConfirm(repo.repo_id, gbFromBytes(repo.size_on_disk)),
    },
  )

  const hubUrl = (repo: ModelRepo) =>
    'https://huggingface.co/' +
    (repo.repo_type === 'model' ? '' : repo.repo_type + 's/') +
    repo.repo_id

  // The size bar scales against the largest repo so relative cost reads at
  // a glance
  const largest = $derived(
    Math.max(1, ...(cache?.repos ?? []).map((r) => r.size_on_disk)),
  )
</script>

<form
  class="dlform"
  onsubmit={(e) => {
    e.preventDefault()
    const repo = repoInput.trim()
    if (repo && !repoIdHint(repo)) void startDownload.run(repo)
  }}
>
  <TextField
    hideLabel
    label="Hugging Face repo to download"
    placeholder="org/name, e.g. black-forest-labs/FLUX.1-dev"
    bind:value={repoInput}
    error={repoHint}
  />
  <Button
    size="sm"
    type="submit"
    disabled={!repoInput.trim() || !!repoHint || startDownload.busy}
    title="download this repo into the hub cache"
  >
    <Download />
    Download
  </Button>
</form>

<ActiveDownloads bind:this={downloads} onfinished={() => cacheRead.refresh()} />

{#if cache?.warnings.length}
  <p class="muted" title={cache.warnings.join('\n')}>
    {cache.warnings.length} cache
    {cache.warnings.length === 1 ? 'entry' : 'entries'} skipped - not model repos
    (hover for detail)
  </p>
{/if}

<LoadState
  of={cacheRead}
  label="the hub cache"
  empty={cache !== null && cache.repos.length === 0}
>
  {#snippet emptyText()}The hub cache is empty - models land here the first time
    a workflow downloads them.{/snippet}
  {#if cache}
    <div class="models">
      <Table.Root>
        <Table.Header>
          <Table.Row>
            <Table.Head></Table.Head>
            <Table.Head>repo</Table.Head>
            <Table.Head>size</Table.Head>
            <Table.Head class="wideonly">files</Table.Head>
            <Table.Head class="wideonly" title={LAST_USED_TIP}>
              last used
            </Table.Head>
            <Table.Head></Table.Head>
          </Table.Row>
        </Table.Header>
        <Table.Body>
          {#each cache.repos as repo (repo.repo_id)}
            <Table.Row>
              <Table.Cell>
                <IconButton
                  icon={expanded[repo.repo_id] ? ChevronDown : ChevronRight}
                  title={expanded[repo.repo_id]
                    ? 'hide revisions'
                    : 'show cached revisions'}
                  onclick={() =>
                    (expanded[repo.repo_id] = !expanded[repo.repo_id])}
                  label="toggle revisions for {repo.repo_id}"
                />
              </Table.Cell>
              <Table.Cell>
                <div class="repo">
                  {repo.repo_id}
                  {#if repo.repo_type !== 'model'}
                    <Badge variant="secondary">{repo.repo_type}</Badge>
                  {/if}
                  <CopyButton
                    text={repo.repo_id}
                    label="copy model id to clipboard"
                  />
                  <IconButton
                    icon={ExternalLink}
                    label="open on huggingface.co"
                    href={hubUrl(repo)}
                    target="_blank"
                    rel="noreferrer"
                  />
                </div>
              </Table.Cell>
              <Table.Cell class="num">
                <div class="size">
                  <span
                    class="sizebar"
                    style="width: {(100 * repo.size_on_disk) / largest}%"
                  ></span>
                  {formatBytes(repo.size_on_disk)}
                </div>
              </Table.Cell>
              <Table.Cell class="num muted wideonly">
                {repo.nb_files}
              </Table.Cell>
              <LastUsedCell
                class="wideonly"
                lastJobUse={repo.last_job_use}
                lastAccessed={repo.last_accessed}
              />
              <Table.Cell>
                <IconButton
                  icon={Trash2}
                  title="delete every cached revision of this repo"
                  onclick={() => remove.run(repo)}
                  disabled={remove.busy}
                  label="delete {repo.repo_id} from the cache"
                />
              </Table.Cell>
            </Table.Row>
            {#if expanded[repo.repo_id]}
              {#each repo.revisions as revision (revision.commit_hash)}
                <Table.Row class="revision">
                  <Table.Cell></Table.Cell>
                  <Table.Cell class="muted">
                    <code>{revision.commit_hash.slice(0, 12)}</code>
                    {#if revision.refs.length}({revision.refs.join(', ')}){/if}
                  </Table.Cell>
                  <Table.Cell class="num muted">
                    {formatBytes(revision.size_on_disk)}
                  </Table.Cell>
                  <Table.Cell class="wideonly"></Table.Cell>
                  <Table.Cell class="num muted lastused wideonly">
                    {#if revision.last_modified}<Time
                        at={revision.last_modified}
                        mode="day"
                      />{:else}—{/if}
                  </Table.Cell>
                  <Table.Cell></Table.Cell>
                </Table.Row>
              {/each}
            {/if}
          {/each}
        </Table.Body>
      </Table.Root>
    </div>
  {/if}
</LoadState>

<style>
  .dlform {
    display: flex;
    align-items: flex-start;
    gap: var(--space-2);
    max-width: 40rem;
  }
  .repo {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0 var(--space-1);
    overflow-wrap: anywhere;
  }
  .size {
    position: relative;
    isolation: isolate;
    min-width: 5rem;
    padding: var(--space-1);
  }
  .sizebar {
    position: absolute;
    z-index: -1;
    inset-block: 0;
    left: 0;
    border-radius: var(--radius-sm);
    background: var(--muted);
  }
  /* repo and size are what a phone needs; the rest is on a wider screen */
  @media (max-width: 640px) {
    .models :global(.wideonly) {
      display: none;
    }
  }
</style>
