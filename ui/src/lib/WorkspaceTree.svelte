<script lang="ts">
  // The sidebar's workspaces: the default one, the folders, then the rest.
  // The open workspace shows its sections. A workspace is filed by dragging
  // it onto a folder or onto another workspace (a new folder, named in
  // place), and out by dropping it below the list; its menu does the same
  // without a drag, for a keyboard or a phone. What a move writes is
  // wsGroups.ts, and the write with its undo wsFolders.svelte.ts
  import { tick, untrack } from 'svelte'
  import {
    SideNavLink,
    SideNavMenu,
    SideNavMenuItem,
  } from 'carbon-components-svelte'
  import View from 'carbon-icons-svelte/lib/View.svelte'
  import Folder from 'carbon-icons-svelte/lib/Folder.svelte'
  import FolderOpen from 'carbon-icons-svelte/lib/FolderOpen.svelte'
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

  const keys = treeKeys({
    toggle: setOpen,
    rename: (key) => (renaming = key),
  })
</script>

<!-- identity, not state: the workspace's own hue, the same on every page -->
{#snippet dot(name: string)}
  <span class="dot" style:--ws-dot={wsColor(name)}></span>
{/snippet}

{#snippet size(name: string)}
  {#if workspace.usage[name]}
    <span class="size" title="{workspace.usage[name].files} files">
      {formatBytes(workspace.usage[name].bytes)}
    </span>
  {/if}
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
    <ul>
      {#if name === expanded}
        <SideNavMenu
          bind:expanded={unfolded}
          text={own}
          title={name}
          aria-label="{name} pages"
          isActive
        >
          {#snippet icon()}{@render dot(name)}{/snippet}
          {#snippet badge()}{@render size(name)}{/snippet}
          {#each WS_ITEMS as item (item.section)}
            <SideNavMenuItem
              href={wsHref(name, item.section)}
              text={item.label}
              title={item.label}
              isSelected={wsSection === item.section}
            />
          {/each}
        </SideNavMenu>
      {:else}
        <SideNavLink
          href={switchHref(name, route.view, liveQuery.now)}
          title={name}
          draggable={movable}
        >
          {#snippet icon()}{@render dot(name)}{/snippet}
          {#snippet badge()}{@render size(name)}{/snippet}
          {#if said}<span class="bx--visually-hidden">{said}</span>{/if}{own}
        </SideNavLink>
      {/if}
    </ul>
    {#if movable}
      <span class="menu">
        <ItemMenu
          label="Move {name}"
          entries={moveMenu(tree.entries, name)}
          onselect={(id) => chooseWs(name, id)}
        />
      </span>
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
      <FolderName
        name={folder.name}
        refuse={(to) => folderNameError(to, folder.name, workspace.placed)}
        ondone={(to) => rename(folder, to)}
      />
    {:else}
      <ul data-kids={folder.key}>
        <SideNavMenu
          bind:expanded={() => isOpen, (open) => setOpen(folder.key, open)}
          text={shownName(folder)}
          icon={isOpen ? FolderOpen : Folder}
          isActive={folder.key === home}
          data-folder={folder.key}
          title="{shownName(folder)}: a folder of {folder.names.length} {folder
            .names.length === 1
            ? 'workspace'
            : 'workspaces'}"
        >
          {#snippet badge()}<span class="size">
              {folder.names.length}
            </span>{/snippet}
          {#if isOpen}
            {#each folder.names as name (name)}
              {@render wsRow(name, { prefix: folder.name })}
            {/each}
          {/if}
        </SideNavMenu>
      </ul>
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
  </li>
{/snippet}

<li>
  <ul class={{ dragging: drag.name }} {@attach drag.attach} {@attach keys}>
    {#each tree.entries as entry (entry.kind === 'ws' ? entry.name : entry.key)}
      {#if entry.kind === 'ws'}
        {@render wsRow(entry.name, { loose: true })}
      {:else}
        {@render folderRow(entry)}
      {/if}
    {/each}
    {#if draggedFrom}
      <li
        class={['outzone muted', { target: drag.over === 'out' }]}
        data-drop="out"
      >
        Move out of {shownName(draggedFrom)}
      </li>
    {/if}
  </ul>
</li>
{#if tree.hidden.length}
  <SideNavMenu text="{tree.hidden.length} hidden" icon={View}>
    {#each tree.hidden as name (name)}{@render wsRow(name)}{/each}
  </SideNavMenu>
{/if}

<style>
  .row {
    position: relative;
  }
  .dot {
    display: block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--ws-dot);
  }
  .size {
    font-size: var(--cds-label-01-font-size);
    font-weight: 400;
    color: var(--cds-text-helper);
  }
  /* The menu sits over the row's own end while the row is pointed at or
     holds focus, so it costs the name no width */
  .menu {
    position: absolute;
    top: 0;
    right: 0;
    opacity: 0;
    background: var(--cds-layer-hover);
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
  /* Where the dragged workspace would land */
  .target {
    outline: 2px solid var(--cds-border-interactive);
    outline-offset: -2px;
    background: var(--cds-highlight);
  }
  .dragged {
    opacity: 0.5;
  }
  .outzone {
    margin: var(--cds-spacing-03) var(--cds-spacing-05);
    padding: var(--cds-spacing-03);
    border: 1px dashed var(--cds-border-strong);
    font-size: var(--cds-label-01-font-size);
    text-align: center;
  }
  /* the row under the pointer is the drop's to mark, not hover's */
  .dragging .menu {
    display: none;
  }
</style>
