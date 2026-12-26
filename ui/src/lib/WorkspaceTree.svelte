<script lang="ts">
  // The sidebar's workspaces: the default one, the folders, then the rest.
  // The open workspace shows its sections. A workspace is filed by dragging
  // it onto a folder or onto another workspace (a new folder, named in
  // place), and out by dropping it below the list; its menu does the same
  // without a drag, for a keyboard or a phone. What a move writes is
  // wsGroups.ts, and the write with its undo wsFolders.svelte.ts
  import { tick, untrack } from 'svelte'
  import {
    ChevronDown,
    ChevronRight,
    Eye,
    Folder,
    FolderOpen,
  } from '@lucide/svelte'
  import { slide } from 'svelte/transition'
  import { prefersReducedMotion } from 'svelte/motion'
  import { liveQuery, route } from './router.svelte'
  import { WS_ITEMS } from './navItems'
  import { switchHref, wsHref } from './routes'
  import { DEFAULT_WORKSPACE, workspace } from './workspace.svelte'
  import { formatBytes } from './format'
  import { wsColor } from './wsColor'
  import {
    folderKey,
    folderNameError,
    folderOf,
    groupWorkspaces,
    membersOf,
    moveTo,
    moveToNew,
    newFolderName,
    splitName,
    type WsFolder,
  } from './wsGroups'
  import { WorkspaceDrag } from './wsDrag.svelte'
  import { filing } from './wsFolders.svelte'
  import { hiddenWorkspaces } from './hiddenWorkspaces.svelte'
  import { storageGet, storageSet } from './storage'
  import { treeKeys } from './treeKeys'
  import FolderName from './FolderName.svelte'
  import NavItem from './NavItem.svelte'
  import ItemMenu from './ui/ItemMenu.svelte'
  import type { MenuEntry } from './ui/itemMenu'

  let { collapsed }: { collapsed: boolean } = $props()

  // The workspace whose sections are open: the route's when it names one,
  // else the one the UI is scoped to (a shared or server page still sits
  // inside a workspace's context)
  const expanded = $derived(
    route.view.kind === 'ws' ? route.view.workspace : workspace.current,
  )
  const wsSection = $derived(
    route.view.kind === 'ws' ? route.view.section : null,
  )
  // A switch is shown, not just repainted: the new workspace's sections
  // slide open where the old ones slid shut, and its name row settles from
  // a stronger --select tint to the block's resting one. The first render
  // is not a switch, so the flash waits for `expanded` to change. Both
  // honour the reduced-motion preference the way `.pulse-dot` does.
  let switched = $state(false)
  // The open workspace's sections folded away, until another one opens
  let folded = $state(false)
  // the initial value on purpose: it is what a later change is compared to
  let seen = untrack(() => expanded)
  $effect(() => {
    if (expanded !== seen) {
      seen = expanded
      switched = true
      folded = false
    }
  })
  const motion = $derived({ duration: prefersReducedMotion.current ? 0 : 150 })

  const tree = $derived(
    groupWorkspaces(workspace.names ?? [workspace.current], {
      hidden: hiddenWorkspaces.names,
      open: workspace.current,
      placed: workspace.placed,
    }),
  )
  const folders = $derived(tree.entries.filter((e) => e.kind === 'folder'))
  const shownName = (f: WsFolder) => (f.auto ? `${f.name}-…` : f.name)

  let openFolders = $state(storageGet<string[]>('open-ws-folders', []))
  function setOpen(key: string, open: boolean) {
    if (openFolders.includes(key) === open) return
    openFolders = open
      ? [...openFolders, key]
      : openFolders.filter((k) => k !== key)
    storageSet('open-ws-folders', openFolders)
  }
  // Going to a workspace opens the folder it is in; it can be shut again
  const home = $derived(folderOf(tree.entries, expanded)?.key)
  $effect(() => {
    void expanded
    if (home) untrack(() => setOpen(home, true))
  })
  let showHidden = $state(false)

  // ---- filing: one placement each, with an undo
  let renaming = $state<string | null>(null)

  async function into(name: string, folder: WsFolder) {
    setOpen(folderKey(folder.name), true)
    await filing.run(
      moveTo(tree.entries, name, folder),
      `Moved ${name} to ${folder.name}`,
    )
  }
  const out = (name: string) =>
    filing.run(
      moveTo(tree.entries, name, ''),
      `Moved ${name} out of its folder`,
    )

  /** A new folder holding `names`, its name open to be typed over */
  async function together(names: string[]) {
    const folder = newFolderName(names, workspace.placed)
    const key = folderKey(folder)
    setOpen(key, true)
    const done = await filing.run(
      moveToNew(tree.entries, names, folder),
      `Moved ${names.join(' and ')} to ${folder}`,
    )
    if (done) renaming = key
  }
  function rename(folder: WsFolder, to: string | null) {
    renaming = null
    if (to === null) return
    setOpen(folderKey(to), openFolders.includes(folder.key))
    void filing.run(
      moveToNew(tree.entries, membersOf(folder, workspace.placed), to),
      `Renamed ${shownName(folder)} to ${to}`,
    )
  }
  const ungroup = (folder: WsFolder) =>
    filing.run(
      moveToNew(tree.entries, membersOf(folder, workspace.placed), ''),
      `Ungrouped ${shownName(folder)}`,
    )

  function wsMenu(name: string): MenuEntry[] {
    const from = folderOf(tree.entries, name)
    return [
      ...(from
        ? [
            {
              kind: 'action' as const,
              id: 'out',
              label: `Move out of ${shownName(from)}`,
            },
          ]
        : []),
      ...folders
        .filter((f) => f !== from)
        .map((f) => ({
          kind: 'action' as const,
          id: f.key,
          label: `Move to ${shownName(f)}`,
        })),
      { kind: 'action', id: 'new', label: 'Move to a new folder' },
    ]
  }
  function chooseWs(name: string, id: string) {
    const folder = folders.find((f) => f.key === id)
    if (folder) void into(name, folder)
    else if (id === 'out') void out(name)
    else void together([name])
  }
  const FOLDER_MENU: MenuEntry<'rename' | 'ungroup'>[] = [
    { kind: 'action', id: 'rename', label: 'Rename' },
    { kind: 'action', id: 'ungroup', label: 'Ungroup' },
  ]
  async function chooseFolder(folder: WsFolder, id: 'rename' | 'ungroup') {
    if (id === 'ungroup') return void ungroup(folder)
    // once the menu has shut and handed focus back
    await tick()
    renaming = folder.key
  }

  // ---- dragging
  const drag = new WorkspaceDrag({
    takes: (name, id) => {
      const from = folderOf(tree.entries, name)?.key
      return id === 'out' ? !!from : id !== from && id !== `ws:${name}`
    },
    drop: (name, id) => {
      const folder = folders.find((f) => f.key === id)
      if (folder) void into(name, folder)
      else if (id === 'out') void out(name)
      else void together([id.slice('ws:'.length), name])
    },
  })
  const draggedFrom = $derived(
    drag.name ? folderOf(tree.entries, drag.name) : undefined,
  )

  const keys = treeKeys({
    toggle: setOpen,
    rename: (key) => (renaming = key),
  })
</script>

<!-- in a folder whose name the workspace's starts with, that part is read
     out, not drawn: it would take the width that tells the rows apart -->
{#snippet wsName(name: string, prefix?: string)}
  {const { said, own } = $derived(splitName(name, prefix))}
  <span class="name">
    {#if said}<span class="sr-only">{said}</span>{/if}{own}
  </span>
{/snippet}

{#snippet size(name: string)}
  {#if workspace.usage[name]}
    <span class="num muted size" title="{workspace.usage[name].files} files">
      {formatBytes(workspace.usage[name].bytes)}
    </span>
  {/if}
{/snippet}

{#snippet menu(name: string)}
  {#if name !== DEFAULT_WORKSPACE && workspace.root}
    <span class="menu">
      <ItemMenu
        label="Move {name}"
        entries={wsMenu(name)}
        onselect={(id) => chooseWs(name, id)}
      />
    </span>
  {/if}
{/snippet}

<!-- `loose`: outside every folder, so another workspace dropped on it makes
     one of the two. In a folder the folder is the target, and the default
     workspace is never in one -->
{#snippet wsRow(name: string, { prefix = '', loose = false } = {})}
  {const movable = $derived(
    name !== DEFAULT_WORKSPACE && !!workspace.root && !collapsed,
  )}
  {const target = $derived(loose && movable ? `ws:${name}` : undefined)}
  {#if name === expanded}
    <!-- The open workspace is one block: a --select rail and tint
         behind its name and sections, a guide line down its children,
         so siblings read as outside it -->
    <div
      class={[
        'ws open',
        { flash: switched, target: target && drag.over === target },
      ]}
      style:--ws-dot={wsColor(name)}
      data-drop={target}
    >
      {#if collapsed}
        <span class="dot solo" title={name}></span>
      {:else}
        <div
          class={['row', { dragged: drag.name === name }]}
          draggable={movable}
          data-drag={movable ? name : undefined}
        >
          <span class="wsname" title={name}>
            <button
              class="bare fold"
              aria-expanded={!folded}
              aria-label="{name} pages"
              title={folded ? 'show its pages' : 'hide its pages'}
              onclick={() => (folded = !folded)}
            >
              {#if folded}<ChevronRight size={15} />{:else}<ChevronDown
                  size={15}
                />{/if}
            </button>
            <span class="dot"></span>
            {@render wsName(name, prefix)}
            {@render size(name)}
          </span>
          {@render menu(name)}
        </div>
      {/if}
      {#if !folded || collapsed}
        <div class={['sections', { collapsed }]} transition:slide={motion}>
          {#each WS_ITEMS as item (item.section)}
            <NavItem
              href={wsHref(name, item.section)}
              icon={item.icon}
              label={item.label}
              current={wsSection === item.section}
              {collapsed}
              nested
            />
          {/each}
        </div>
      {/if}
    </div>
  {:else if collapsed}
    <a
      class="plain dotlink"
      href={switchHref(name, route.view, liveQuery.now)}
      title={name}
      aria-label="{name} workspace"
      style:--ws-dot={wsColor(name)}
    >
      <span class="dot solo"></span>
    </a>
  {:else}
    <div
      class={[
        'row',
        { dragged: drag.name === name, target: target && drag.over === target },
      ]}
      draggable={movable}
      data-drag={movable ? name : undefined}
      data-drop={target}
    >
      <a
        class="plain ws shut"
        href={switchHref(name, route.view, liveQuery.now)}
        title={name}
        draggable={movable}
        style:--ws-dot={wsColor(name)}
      >
        <ChevronRight size={15} class="chev" />
        <span class="dot"></span>
        {@render wsName(name, prefix)}
        {@render size(name)}
      </a>
      {@render menu(name)}
    </div>
  {/if}
{/snippet}

{#snippet folderRow(folder: WsFolder)}
  {const isOpen = $derived(openFolders.includes(folder.key))}
  {const Icon = $derived(isOpen ? FolderOpen : Folder)}
  <div
    class={['folder', { target: drag.over === folder.key }]}
    data-drop={folder.key}
  >
    <div class="row">
      {#if renaming === folder.key}
        <span class="ws shut wsfolder">
          <ChevronDown size={15} class="chev" /><Icon size={15} />
        </span>
        <FolderName
          name={folder.name}
          refuse={(to) => folderNameError(to, folder.name, workspace.placed)}
          ondone={(to) => rename(folder, to)}
        />
      {:else}
        <button
          class={[
            'bare ws shut wsfolder',
            { holds: !isOpen && folder.key === home },
          ]}
          aria-expanded={isOpen}
          data-folder={folder.key}
          onclick={() => setOpen(folder.key, !isOpen)}
          title="{shownName(folder)}: a folder of {folder.names.length} {folder
            .names.length === 1
            ? 'workspace'
            : 'workspaces'}"
        >
          {#if isOpen}<ChevronDown size={15} class="chev" />{:else}<ChevronRight
              size={15}
              class="chev"
            />{/if}
          <Icon size={15} class="foldericon" />
          <span class="name">{shownName(folder)}</span>
          <span class="num muted size">{folder.names.length}</span>
        </button>
        {#if workspace.root}
          <span class="menu">
            <ItemMenu
              label="Folder actions for {shownName(folder)}"
              entries={FOLDER_MENU}
              onselect={(id) => void chooseFolder(folder, id)}
            />
          </span>
        {/if}
      {/if}
    </div>
    {#if isOpen}
      <div class="kids" data-kids={folder.key} transition:slide={motion}>
        {#each folder.names as name (name)}
          {@render wsRow(name, { prefix: folder.name })}
        {/each}
      </div>
    {/if}
  </div>
{/snippet}

<div
  class={['tree', { dragging: drag.name }]}
  {@attach drag.attach}
  {@attach keys}
>
  {#each tree.entries as entry (entry.kind === 'ws' ? entry.name : entry.key)}
    {#if entry.kind === 'ws'}
      {@render wsRow(entry.name, { loose: true })}
    {:else if collapsed}
      {#each entry.names as name (name)}{@render wsRow(name)}{/each}
    {:else}
      {@render folderRow(entry)}
    {/if}
  {/each}
  {#if draggedFrom}
    <div
      class={['outzone muted', { target: drag.over === 'out' }]}
      data-drop="out"
    >
      Move out of {shownName(draggedFrom)}
    </div>
  {/if}
</div>
{#if tree.hidden.length && !collapsed}
  <button
    class="bare muted hiddentoggle"
    aria-expanded={showHidden}
    onclick={() => (showHidden = !showHidden)}
  >
    <Eye size={13} />{tree.hidden.length} hidden
  </button>
  {#if showHidden}
    <div class="kids">
      {#each tree.hidden as name (name)}{@render wsRow(name)}{/each}
    </div>
  {/if}
{/if}

<style>
  .tree {
    display: flex;
    flex-direction: column;
  }
  .row {
    position: relative;
    display: flex;
    align-items: center;
    min-width: 0;
  }
  .ws.shut,
  .wsname {
    flex: 1;
    display: flex;
    align-items: center;
    gap: var(--space-2);
    min-height: 1.95rem;
    padding: var(--space-1) var(--space-3) var(--space-1) var(--space-2);
    min-width: 0;
  }
  .name {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .size {
    flex: none;
    font-size: var(--t-xs);
  }
  .ws :global(.chev) {
    flex: none;
    color: var(--muted);
  }
  /* The menu takes the size's place while the row is pointed at or holds
     focus, so it costs the name no width */
  .menu {
    position: absolute;
    right: var(--space-1);
    display: flex;
    opacity: 0;
  }
  .menu :global(.more) {
    padding: var(--space-1);
  }
  .row:hover .menu,
  .row:focus-within .menu,
  .menu:has(:global([aria-expanded='true'])) {
    opacity: 1;
  }
  .row:has(.menu):hover .size,
  .row:has(.menu):focus-within .size,
  .row:has(.menu :global([aria-expanded='true'])) .size {
    visibility: hidden;
  }
  /* No hover to reveal it: it stays, beside the size */
  @media (hover: none) {
    .menu {
      position: static;
      opacity: 1;
    }
    .row:has(.menu) .size {
      visibility: visible !important;
    }
  }
  /* identity, not state: the workspace's own hue, the same on every page */
  .dot {
    flex: none;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--ws-dot);
  }
  .dot.solo {
    align-self: center;
    margin: var(--space-2) 0;
  }
  .ws.shut {
    color: var(--muted);
    border-left: 3px solid transparent;
  }
  .ws.shut:hover {
    color: var(--ink);
    background: var(--panel-2);
  }
  /* The user's place takes --select: a rail down the whole open block and
     a faint tint behind it */
  .ws.open {
    display: flex;
    flex-direction: column;
    margin: var(--space-1) 0;
    border-left: 3px solid var(--select);
    background: color-mix(in srgb, var(--select) 7%, transparent);
  }
  .ws.open .wsname {
    font-weight: 600;
    color: var(--ink);
  }
  .fold {
    flex: none;
    display: inline-flex;
    padding: 0;
    border: 0;
    color: var(--select);
  }
  .ws.open.flash .wsname {
    animation: dw-settle 400ms ease-out;
  }
  @keyframes dw-settle {
    from {
      background: color-mix(in srgb, var(--select) 25%, transparent);
    }
    to {
      background: transparent;
    }
  }
  @media (prefers-reduced-motion: reduce) {
    .ws.open.flash .wsname {
      animation: none;
    }
  }
  /* the guide line that makes the sections the workspace's children */
  .sections {
    display: flex;
    flex-direction: column;
    margin: 0 0 var(--space-1) var(--space-4);
    border-left: 1px solid var(--line);
  }
  .sections.collapsed {
    margin-left: 0;
    border-left: 0;
  }
  /* A folder's row is a button that reads as one more row: `bare` drops the
     filled button's ink background, and this the rest of the button chrome.
     Two classes, to beat button.bare and the themed button:hover. Its name
     is in ink, so it stands apart from the workspaces around it */
  .ws.wsfolder {
    text-align: left;
    font: inherit;
    color: var(--ink);
    border-width: 0 0 0 3px;
    border-radius: 0;
  }
  .ws.wsfolder:hover {
    filter: none;
  }
  span.ws.wsfolder {
    flex: none;
    padding-right: var(--space-2);
  }
  .ws.wsfolder :global(.foldericon) {
    flex: none;
  }
  /* shut over the open workspace: the place shows on the folder instead */
  .ws.wsfolder.holds {
    border-left-color: var(--select);
    font-weight: 600;
  }
  /* and the one down a folder's workspaces, under its chevron */
  .kids {
    margin-left: var(--space-4);
    border-left: 1px solid var(--line);
  }
  /* Where the dragged workspace would land */
  .target {
    outline: 2px solid var(--select);
    outline-offset: -2px;
    background: color-mix(in srgb, var(--select) 16%, transparent);
  }
  .dragged {
    opacity: 0.5;
  }
  .outzone {
    margin: var(--space-1) var(--space-2);
    padding: var(--space-2);
    border: 1px dashed var(--line);
    border-radius: var(--radius-1);
    font-size: var(--t-xs);
    text-align: center;
  }
  /* the row under the pointer is the drop's to mark, not hover's */
  .tree.dragging .menu {
    display: none;
  }
  /* hidden rows carry the "hidden" toggle's label, not a faded colour: an
     opacity on --muted text falls below AA in both themes */
  .hiddentoggle {
    display: inline-flex;
    gap: var(--space-1);
    align-items: center;
    font-size: var(--t-sm);
    padding: var(--space-1) var(--space-2);
  }
  .dotlink {
    display: flex;
    justify-content: center;
  }
  .dotlink:hover {
    background: var(--panel-2);
  }
</style>
