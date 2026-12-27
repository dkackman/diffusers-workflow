<script lang="ts">
  import { Button, Search, SelectableTag, Tile } from 'carbon-components-svelte'
  import AddComment from 'carbon-icons-svelte/lib/AddComment.svelte'
  import Add from 'carbon-icons-svelte/lib/Add.svelte'
  import { api } from '../api'
  import { matchWords } from '../matchWords'
  import { resource } from '../resource.svelte'
  import LoadState from '../ui/LoadState.svelte'
  import PageHeader from '../ui/PageHeader.svelte'
  import FolderGroups from '../FolderGroups.svelte'
  import { groupOf, leafOf } from '../grouping'
  import HintBar from '../HintBar.svelte'
  import { sharedHref } from '../routes'
  import { writableRoot } from '../libraries'
  import type { PromptDetail } from '../types'
  import { hashState } from '../router.svelte'
  import ListSort, { listSort, newestFirst } from '../ui/ListSort.svelte'
  import Time from '../ui/Time.svelte'

  // In the hash, so Back from a prompt - or a shared link - keeps it
  const filter = hashState('q', '')
  const sort = listSort()

  // A prompt an agent saves shows within one feed interval, marked
  const list = resource(() => api.listPrompts(), {
    watch: ['prompts'],
    rows: (data) => data.prompts.map((name) => [name, data.details[name]]),
  })
  const prompts = $derived(list.data?.prompts ?? [])
  const details = $derived<Record<string, PromptDetail>>(
    list.data?.details ?? {},
  )
  const promptDir = $derived(writableRoot(list.data?.libraries ?? []))

  const matching = $derived(
    prompts.filter((name) => {
      const detail = details[name]
      return matchWords(
        filter.value,
        name,
        detail?.description,
        detail?.intended_model,
        ...(detail?.tags ?? []),
      )
    }),
  )
  // Newest first is one list across the folders
  const newest = $derived(sort.value === 'newest')
  const visible = $derived(
    newest ? newestFirst(matching, (name) => details[name]?.mtime) : matching,
  )

  const href = (name: string) => sharedHref('prompt-edit', ...name.split('/'))
</script>

{#snippet search()}
  <Search
    labelText="filter…"
    size="sm"
    placeholder="filter…"
    bind:value={filter.value}
    class="filter"
  />
{/snippet}
<PageHeader title="Prompts" filter={search}>
  {#snippet actions()}<ListSort {sort} /><Button
      kind="ghost"
      size="small"
      icon={Add}
      iconDescription="new prompt"
      href={sharedHref('prompt-edit')}
    />{/snippet}
</PageHeader>

<HintBar storageKey="prompt-hint-dismissed">
  Write a prompt once, reuse it anywhere: a workflow argument set to prompt:name
  loads its text at run time.
</HintBar>

<LoadState
  of={list}
  label="prompts"
  empty={visible.length === 0}
  filtered={filter.value !== '' && prompts.length > 0}
  onclear={() => (filter.value = '')}
>
  {#snippet emptyIcon()}<AddComment size={32} />{/snippet}
  {#snippet emptyText()}No prompts yet — the + above creates the first one.{/snippet}
  <FolderGroups
    names={visible}
    collapseKey="collapsed-prompt-folders"
    filterActive={filter.value !== ''}
    groupOf={newest ? () => '' : undefined}
    newHref={sharedHref('prompt-edit')}
    onnewingroup={(group) =>
      sessionStorage.setItem('dw-prompt-editor-folder', group)}
  >
    {#snippet card(name)}
      {const detail = $derived(details[name])}
      <!-- The link is an overlay rather than a wrapper: buttons may not
         nest inside an anchor, and the chips are real buttons -->
      <div class={['card', { 'row-changed': list.changed.has(name) }]}>
        <Tile>
          <a
            class="cardcover"
            href={href(name)}
            aria-label="edit {name}"
            title={detail?.description || detail?.text || undefined}
          ></a>
          <span class="cardtop">
            <span class="cardname" title={name}>{leafOf(name)}</span>
            {#if details[name]?.origin && details[name].origin !== 'workspace'}
              <span
                class="origin muted"
                title="read-only: from the {details[name].origin} library"
              >
                {details[name].origin}
              </span>
            {/if}
          </span>
          <!-- One list across the folders moves the folder onto the card, as
           the Workflows page does -->
          {#if newest && groupOf(name)}
            <span class="cardfolder muted">{groupOf(name)}</span>
          {/if}
          {#if detail?.description || detail?.text}
            <span class="carddesc muted">
              {detail.description || detail.text}
            </span>
          {/if}
          {#if detail?.mtime}
            <span class="stamp muted">
              <Time at={detail.mtime} label="changed" />
            </span>
          {/if}
          {#if detail?.intended_model || detail?.tags?.length}
            <span class="cardtags">
              {#if detail?.intended_model}
                <SelectableTag
                  size="sm"
                  type="blue"
                  selected={filter.value === detail.intended_model}
                  onclick={() =>
                    (filter.value =
                      filter.value === detail.intended_model
                        ? ''
                        : detail.intended_model)}
                  title="written for {detail.intended_model} - click to filter, click again to show all"
                >
                  {detail.intended_model}
                </SelectableTag>
              {/if}
              {#each detail?.tags ?? [] as tag (tag)}
                <SelectableTag
                  size="sm"
                  selected={filter.value === tag}
                  onclick={() =>
                    (filter.value = filter.value === tag ? '' : tag)}
                  title="click to filter by this tag, click again to show all"
                >
                  {tag}
                </SelectableTag>
              {/each}
            </span>
          {/if}
        </Tile>
      </div>
    {/snippet}
  </FolderGroups>
</LoadState>

<!-- Outside LoadState, so an empty, filtered or failed page still says it -->
{#if promptDir}
  <p class="dir muted">
    read from <span class="path">{promptDir}</span>
  </p>
{/if}

<style>
  .card {
    position: relative;
  }
  .card:hover .cardname {
    text-decoration: underline;
  }
  .cardcover {
    position: absolute;
    inset: 0;
  }
  .cardtop {
    display: flex;
    align-items: baseline;
    gap: var(--cds-spacing-03);
  }
  .cardname {
    flex: 1;
    min-width: 0;
    font-weight: 600;
    overflow-wrap: anywhere;
  }
  .origin,
  .stamp,
  .carddesc,
  .dir {
    font-size: var(--cds-label-01-font-size);
  }
  .cardname,
  .carddesc {
    display: -webkit-box;
    -webkit-line-clamp: 2;
    line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  /* Above the link that covers the card */
  .cardtags {
    position: relative;
    display: flex;
    flex-wrap: wrap;
    gap: var(--cds-spacing-02);
    margin-top: var(--cds-spacing-03);
  }
  .stamp {
    display: block;
  }
  .path {
    font-family: var(--cds-code-01-font-family);
    word-break: break-all;
  }
</style>
