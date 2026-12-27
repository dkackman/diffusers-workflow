<script lang="ts">
  import { repoIdHint } from '../repoId'
  import type { Resource } from '../resource.svelte'
  import ActiveDownloads from '../ActiveDownloads.svelte'
  import LoadState from '../ui/LoadState.svelte'
  import { formatBytes, gbFromBytes } from '../format'
  import Time from '../ui/Time.svelte'
  import ChevronDown from 'carbon-icons-svelte/lib/ChevronDown.svelte'
  import ChevronRight from 'carbon-icons-svelte/lib/ChevronRight.svelte'
  import Download from 'carbon-icons-svelte/lib/Download.svelte'
  import Launch from 'carbon-icons-svelte/lib/Launch.svelte'
  import TrashCan from 'carbon-icons-svelte/lib/TrashCan.svelte'
  import { api } from '../api'
  import { action } from '../action.svelte'
  import { modelDeleteConfirm } from '../destructive'
  import {
    Button,
    CopyButton,
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow,
    Tag,
    TextInput,
  } from 'carbon-components-svelte'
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
  <TextInput
    hideLabel
    labelText="Hugging Face repo to download"
    size="sm"
    placeholder="org/name, e.g. black-forest-labs/FLUX.1-dev"
    bind:value={repoInput}
    invalid={!!repoHint}
    invalidText={repoHint ?? ''}
  />
  <Button
    size="small"
    icon={Download}
    type="submit"
    disabled={!repoInput.trim() || !!repoHint || startDownload.busy}
    title="download this repo into the hub cache"
  >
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
      <Table size="short">
        <TableHead>
          <TableRow>
            <TableHeader></TableHeader>
            <TableHeader>repo</TableHeader>
            <TableHeader>size</TableHeader>
            <TableHeader class="wideonly">files</TableHeader>
            <TableHeader class="wideonly" title={LAST_USED_TIP}>
              last used
            </TableHeader>
            <TableHeader></TableHeader>
          </TableRow>
        </TableHead>
        <TableBody>
          {#each cache.repos as repo (repo.repo_id)}
            <TableRow>
              <TableCell>
                <Button
                  kind="ghost"
                  size="small"
                  icon={expanded[repo.repo_id] ? ChevronDown : ChevronRight}
                  iconDescription={expanded[repo.repo_id]
                    ? 'hide revisions'
                    : 'show cached revisions'}
                  onclick={() =>
                    (expanded[repo.repo_id] = !expanded[repo.repo_id])}
                  aria-label="toggle revisions for {repo.repo_id}"
                />
              </TableCell>
              <TableCell>
                <div class="repo">
                  {repo.repo_id}
                  {#if repo.repo_type !== 'model'}
                    <Tag size="sm">{repo.repo_type}</Tag>
                  {/if}
                  <CopyButton
                    size="sm"
                    kind="ghost"
                    text={repo.repo_id}
                    iconDescription="copy model id to clipboard"
                  />
                  <Button
                    kind="ghost"
                    size="small"
                    icon={Launch}
                    iconDescription="open on huggingface.co"
                    href={hubUrl(repo)}
                    target="_blank"
                    rel="noreferrer"
                  />
                </div>
              </TableCell>
              <TableCell class="num">
                <div class="size">
                  <span
                    class="sizebar"
                    style="width: {(100 * repo.size_on_disk) / largest}%"
                  ></span>
                  {formatBytes(repo.size_on_disk)}
                </div>
              </TableCell>
              <TableCell class="num muted wideonly">{repo.nb_files}</TableCell>
              <LastUsedCell
                class="wideonly"
                lastJobUse={repo.last_job_use}
                lastAccessed={repo.last_accessed}
              />
              <TableCell>
                <Button
                  kind="ghost"
                  size="small"
                  icon={TrashCan}
                  iconDescription="delete every cached revision of this repo"
                  onclick={() => remove.run(repo)}
                  disabled={remove.busy}
                  aria-label="delete {repo.repo_id} from the cache"
                />
              </TableCell>
            </TableRow>
            {#if expanded[repo.repo_id]}
              {#each repo.revisions as revision (revision.commit_hash)}
                <TableRow class="revision">
                  <TableCell></TableCell>
                  <TableCell class="muted">
                    <code>{revision.commit_hash.slice(0, 12)}</code>
                    {#if revision.refs.length}({revision.refs.join(', ')}){/if}
                  </TableCell>
                  <TableCell class="num muted">
                    {formatBytes(revision.size_on_disk)}
                  </TableCell>
                  <TableCell class="wideonly"></TableCell>
                  <TableCell class="num muted lastused wideonly">
                    {#if revision.last_modified}<Time
                        at={revision.last_modified}
                        mode="day"
                      />{:else}—{/if}
                  </TableCell>
                  <TableCell></TableCell>
                </TableRow>
              {/each}
            {/if}
          {/each}
        </TableBody>
      </Table>
    </div>
  {/if}
</LoadState>

<style>
  .dlform {
    display: flex;
    align-items: flex-start;
    gap: var(--cds-spacing-03);
    max-width: 40rem;
  }
  .repo {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0 var(--cds-spacing-02);
    overflow-wrap: anywhere;
  }
  .size {
    position: relative;
    min-width: 5rem;
    padding: var(--cds-spacing-02);
  }
  .sizebar {
    position: absolute;
    inset-block: 0;
    left: 0;
    background: var(--cds-interactive);
    opacity: 0.12;
  }
  /* repo and size are what a phone needs; the rest is on a wider screen */
  @media (max-width: 640px) {
    .models :global(.wideonly) {
      display: none;
    }
  }
</style>
