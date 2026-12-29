<script lang="ts">
  // The sidebar's workspaces: the default one, the folders, then the rest.
  // The open workspace shows its sections. A workspace is filed by dragging
  // it onto a folder or onto another workspace (a new folder, named in
  // place), and out by dropping it below the list; its menu does the same
  // without a drag, for a keyboard or a phone. What a move writes is
  // wsGroups.ts, and the write with its undo wsFolders.svelte.ts
  import { tick, untrack } from 'svelte'
  import ChevronRight from '@lucide/svelte/icons/chevron-right'
  import * as Sidebar from './kit/sidebar'
  import EyeOff from '@lucide/svelte/icons/eye-off'
  import Folder from '@lucide/svelte/icons/folder'
  import FolderOpen from '@lucide/svelte/icons/folder-open'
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
    moveMenu,
    moveTo,
    moveToNew,
    newFolderName,
    shownName,
    splitName,
    type WsFolder,
  } from './wsGroups'
  import { WorkspaceDrag } from './wsDrag.svelte'
  import { filing } from './wsFolders.svelte'
  import { hiddenWorkspaces } from './hiddenWorkspaces.svelte'
  import { storageGet, storageSet } from './storage'
  import { treeKeys } from './treeKeys'
  import FolderName from './FolderName.svelte'
  import ItemMenu from './ui/ItemMenu.svelte'
  import type { MenuEntry } from './ui/itemMenu'

  // The workspace whose sections are open: the route's when it names one,
  // else the one the UI is scoped to (a shared or server page still sits
  // inside a workspace's context)
  const expanded = $derived(
    route.view.kind === 'ws' ? route.view.workspace : workspace.current,
  )
  const wsSection = $derived(
    route.view.kind === 'ws' ? route.view.section : null,
  )
  // The open workspace's sections folded away, until another one opens
  let unfolded = $state(true)
  let showHidden = $state(false)
  $effect(() => {
    void expanded
    unfolded = true
  })

  const tree = $derived(
    groupWorkspaces(workspace.names ?? [workspace.current], {
      hidden: hiddenWorkspaces.names,
      open: workspace.current,
      placed: workspace.placed,
    }),
  )
  const folders = $derived(tree.entries.filter((e) => e.kind === 'folder'))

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

  // ---- filing: one placement each, with an undo
  let renaming = $state<string | null>(null)

  /** An automatic folder a move is about to make real stays open as it was */
  function keepOpen(names: string[]) {
    for (const from of names.map((n) => folderOf(tree.entries, n)))
      if (from?.auto && openFolders.includes(from.key))
        setOpen(folderKey(from.name), true)
  }
  async function into(name: string, folder: WsFolder) {
    keepOpen([name])
    setOpen(folderKey(folder.name), true)
    await filing.run(
      moveTo(tree.entries, name, folder),
      `Moved ${name} to ${folder.name}`,
    )
  }
  function out(name: string) {
    keepOpen([name])
    void filing.run(
      moveTo(tree.entries, name, ''),
      `Moved ${name} out of its folder`,
    )
  }

  /** A new folder holding `names`, its name open to be typed over */
  async function together(names: string[]) {
    const folder = newFolderName(names, workspace.placed)
    const key = folderKey(folder)
    keepOpen(names)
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

  function chooseWs(name: string, id: string) {
    const folder = folders.find((f) => f.key === id)
    if (folder) void into(name, folder)
    else if (id === 'out') out(name)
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
      else if (id === 'out') out(name)
      else void together([id.slice('ws:'.length), name])
    },
  })
  const draggedFrom = $derived(
    drag.name ? folderOf(tree.entries, drag.name) : undefined,
  )

  /** A row's figure, at its end */
  const quiet =
    'text-muted-foreground ml-auto shrink-0 text-xs font-normal group-data-[collapsible=icon]:hidden'

  const keys = treeKeys({
    toggle: setOpen,
    rename: (key) => (renaming = key),
  })
</script>

<!-- identity, not state: the workspace's own hue, the same on every page -->
{#snippet dot(name: string)}
  <span class="grid size-4 shrink-0 place-items-center">
    <span
      class="dot bg-(--ws-dot) size-2 rounded-full"
      style:--ws-dot={wsColor(name)}
    ></span>
  </span>
{/snippet}

{#snippet size(name: string)}
  {#if workspace.usage[name]}
    <span class={['size', quiet]} title="{workspace.usage[name].files} files">
      {formatBytes(workspace.usage[name].bytes)}
    </span>
  {/if}
{/snippet}

{#snippet arrow(open: boolean)}
  <ChevronRight
    class={[
      'text-muted-foreground size-3.5! transition-transform group-data-[collapsible=icon]:hidden',
      open && 'rotate-90',
    ]}
  />
{/snippet}

<!-- `loose`: outside every folder, so another workspace dropped on it makes
     one of the two. In a folder the folder is the target, and the default
     workspace is never in one -->
{#snippet wsRow(name: string, { prefix = '', loose = false } = {})}
  {const movable = $derived(name !== DEFAULT_WORKSPACE && !!workspace.root)}
  {const target = $derived(loose && movable ? `ws:${name}` : undefined)}
  <!-- in a folder whose name the workspace's starts with, that part is read
       out, not drawn: it would take the width that tells the rows apart -->
  {const { said, own } = $derived(splitName(name, prefix))}
  <li
    class={[
      'row',
      { dragged: drag.name === name, target: target && drag.over === target },
    ]}
    draggable={movable}
    data-drag={movable ? name : undefined}
    data-drop={target}
  >
    {#if name === expanded}
      <Sidebar.MenuButton
        size="sm"
        class="text-sm font-medium"
        title={name}
        aria-label="{name} pages"
        aria-expanded={unfolded}
        onclick={() => (unfolded = !unfolded)}
      >
        {@render dot(name)}
        <span data-name>{own}</span>
        {@render size(name)}
        {@render arrow(unfolded)}
      </Sidebar.MenuButton>
    {:else}
      <Sidebar.MenuButton size="sm" class="text-sm">
        {#snippet child({ props })}
          <a
            {...props}
            href={switchHref(name, route.view, liveQuery.now)}
            title={name}
            draggable={movable}
          >
            {@render dot(name)}
            <span data-name>
              {#if said}<span class="sr-only">{said}</span>{/if}{own}
            </span>
            {@render size(name)}
          </a>
        {/snippet}
      </Sidebar.MenuButton>
    {/if}
    {#if movable}
      <span class="menu">
        <ItemMenu
          size="xs"
          label="Move {name}"
          entries={moveMenu(tree.entries, name)}
          onselect={(id) => chooseWs(name, id)}
        />
      </span>
    {/if}
    {#if name === expanded && unfolded}
      <Sidebar.Menu class="mb-1">
        {#each WS_ITEMS as item (item.section)}
          {const here = $derived(wsSection === item.section)}
          <Sidebar.MenuItem>
            <Sidebar.MenuButton isActive={here} size="sm" class="pl-4 text-sm">
              {#snippet child({ props })}
                <a
                  {...props}
                  href={wsHref(name, item.section)}
                  title={item.label}
                  aria-current={here ? 'page' : undefined}
                >
                  <item.icon class={here ? '' : 'text-muted-foreground'} />
                  <span>{item.label}</span>
                </a>
              {/snippet}
            </Sidebar.MenuButton>
          </Sidebar.MenuItem>
        {/each}
      </Sidebar.Menu>
    {/if}
  </li>
{/snippet}

{#snippet folderRow(folder: WsFolder)}
  {const isOpen = $derived(openFolders.includes(folder.key))}
  <li
    class={['row', { target: drag.over === folder.key }]}
    data-drop={folder.key}
  >
    {#if renaming === folder.key}
      <div class="px-1 py-0.5">
        <FolderName
          name={folder.name}
          refuse={(to) => folderNameError(to, folder.name, workspace.placed)}
          ondone={(to) => rename(folder, to)}
        />
      </div>
    {:else}
      <div data-kids={folder.key}>
        <Sidebar.MenuButton
          size="sm"
          class={['text-sm', folder.key === home && 'font-medium']}
          data-folder={folder.key}
          data-home={folder.key === home ? '' : undefined}
          aria-expanded={isOpen}
          title="{shownName(folder)}: a folder of {folder.names.length} {folder
            .names.length === 1
            ? 'workspace'
            : 'workspaces'}"
          onclick={() => setOpen(folder.key, !isOpen)}
        >
          {#if isOpen}<FolderOpen />{:else}<Folder />{/if}
          <span data-name>{shownName(folder)}</span>
          <span class={['size', quiet]}>{folder.names.length}</span>
          {@render arrow(isOpen)}
        </Sidebar.MenuButton>
        {#if isOpen}
          <ul
            class="border-sidebar-border ml-3.5 border-l pl-1.5 group-data-[collapsible=icon]:ml-0 group-data-[collapsible=icon]:border-0 group-data-[collapsible=icon]:pl-0"
          >
            {#each folder.names as name (name)}
              {@render wsRow(name, { prefix: folder.name })}
            {/each}
          </ul>
        {/if}
      </div>
      {#if workspace.root}
        <span class="menu">
          <ItemMenu
            size="xs"
            label="Folder actions for {shownName(folder)}"
            entries={FOLDER_MENU}
            onselect={(id) => void chooseFolder(folder, id)}
          />
        </span>
      {/if}
    {/if}
  </li>
{/snippet}

<ul
  class={['w-full min-w-0', { dragging: drag.name }]}
  {@attach drag.attach}
  {@attach keys}
>
  {#each tree.entries as entry (entry.kind === 'ws' ? entry.name : entry.key)}
    {#if entry.kind === 'ws'}
      {@render wsRow(entry.name, { loose: true })}
    {:else}
      {@render folderRow(entry)}
    {/if}
  {/each}
  {#if draggedFrom}
    <li
      class={[
        'hint m-2 rounded-md border border-dashed p-2 text-center',
        { target: drag.over === 'out' },
      ]}
      data-drop="out"
    >
      Move out of {shownName(draggedFrom)}
    </li>
  {/if}
  {#if tree.hidden.length}
    <li>
      <Sidebar.MenuButton
        size="sm"
        class="text-muted-foreground text-sm"
        aria-expanded={showHidden}
        onclick={() => (showHidden = !showHidden)}
      >
        <EyeOff />
        <span>{tree.hidden.length} hidden</span>
        {@render arrow(showHidden)}
      </Sidebar.MenuButton>
      {#if showHidden}
        <ul>
          {#each tree.hidden as name (name)}{@render wsRow(name)}{/each}
        </ul>
      {/if}
    </li>
  {/if}
</ul>

<style>
  .row {
    position: relative;
  }
  /* The menu sits over the row's own end while the row is pointed at or
     holds focus, so it costs the name no width */
  .menu {
    position: absolute;
    top: 2px;
    right: 2px;
    opacity: 0;
    border-radius: var(--radius-md);
    background: var(--sidebar-accent);
  }
  .row:hover > .menu,
  .row:focus-within > .menu {
    opacity: 1;
  }
  /* No hover to reveal it: it stays */
  @media (hover: none) {
    .menu {
      opacity: 1;
      background: none;
    }
  }
  /* The rail has room for the icon alone */
  :global([data-collapsible='icon']) .menu {
    display: none;
  }
  /* Where the dragged workspace would land */
  .target {
    outline: 2px solid var(--ring);
    outline-offset: -2px;
    border-radius: var(--radius-md);
    background: var(--accent);
  }
  .dragged {
    opacity: 0.5;
  }
  /* the row under the pointer is the drop's to mark, not hover's */
  .dragging .menu {
    display: none;
  }
</style>
