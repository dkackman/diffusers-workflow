<script lang="ts">
  import { PanelLeftClose, PanelLeftOpen, Plus } from '@lucide/svelte'
  import { route } from './router.svelte'
  import { SERVER_ITEMS, SHARED_ITEMS } from './navItems'
  import {
    SECTION_LABELS,
    serverHref,
    sharedHref,
    wsHref,
    type SharedSection,
  } from './routes'
  import { resource } from './resource.svelte'
  import { relistWorkspaces, workspace } from './workspace.svelte'
  import NavItem from './NavItem.svelte'
  import NewWorkspace from './NewWorkspace.svelte'
  import WorkspaceTree from './WorkspaceTree.svelte'

  let {
    collapsed,
    onToggle,
    inert = false,
  }: { collapsed: boolean; onToggle: () => void; inert?: boolean } = $props()

  // A workspace an agent creates or deletes shows within one feed interval:
  // the counter is server-wide, so the open workspace's feed carries it.
  // What the listing holds is module state (workspace.svelte.ts), drawn
  // from there; the resource is how it stays fresh. The open workspace's
  // content moves its "last used" time (LastUsed), so those kinds relist
  // too: one resource, so a poll that moves several lists them once
  resource(() => relistWorkspaces(), {
    watch: ['workspaces', 'workflows', 'jobs', 'gallery', 'assets', 'requests'],
  })
  const sharedSection = $derived(
    route.view.kind === 'shared' ? route.view.section : null,
  )
  const serverSection = $derived(
    route.view.kind === 'server' ? route.view.section : null,
  )

  // prompt-edit sits under Prompts in the nav
  const sharedActive = (s: SharedSection) =>
    sharedSection === s || (s === 'prompts' && sharedSection === 'prompt-edit')

  let adding = $state(false)
  // held here, not in the form, so collapsing the rail keeps a typed name
  let draft = $state('')
</script>

<aside class={{ collapsed }} {inert} aria-label="navigation">
  <div class="top">
    <a class="brand plain" href={wsHref(workspace.current, 'overview')}>dw</a>
    <button
      class="bare icon"
      onclick={(e) => {
        e.currentTarget.focus() // re-expanding leaves the keyboard here
        onToggle()
      }}
      title={collapsed ? 'expand sidebar' : 'collapse sidebar'}
      aria-label={collapsed ? 'expand sidebar' : 'collapse sidebar'}
    >
      {#if collapsed}<PanelLeftOpen size={15} />{:else}<PanelLeftClose
          size={15}
        />{/if}
    </button>
  </div>

  <nav>
    <div class="group" role="group" aria-label="workspaces">
      {#if !collapsed}<span class="grouplabel muted">Workspaces</span>{/if}
      <WorkspaceTree {collapsed} />
      {#if collapsed}
        <!-- the rail has no room for the form or the reason -->
      {:else if adding}
        <NewWorkspace bind:name={draft} onclose={() => (adding = false)} />
      {:else if workspace.root}
        <button
          class="bare item"
          onclick={() => {
            draft = ''
            adding = true
          }}
          title="new workspace"
          aria-label="new workspace"
        >
          <Plus size={15} /><span class="label">new</span>
        </button>
      {:else if workspace.listed}
        <span
          class="muted noroot"
          title="Start the server with --workspace <folder> to add workspaces."
        >
          New workspaces need a workspace folder
        </span>
      {/if}
    </div>

    <div class="rule" aria-hidden="true"></div>
    <div class="group" role="group" aria-label="shared">
      {#if !collapsed}<span class="grouplabel muted">
          {SECTION_LABELS.groups.shared}
        </span>{/if}
      {#each SHARED_ITEMS as item (item.section)}
        <NavItem
          href={sharedHref(item.section)}
          icon={item.icon}
          label={item.label}
          current={sharedActive(item.section)}
          {collapsed}
        />
      {/each}
    </div>

    <div class="rule" aria-hidden="true"></div>
    <div class="group" role="group" aria-label="server">
      {#if !collapsed}<span class="grouplabel muted">
          {SECTION_LABELS.groups.server}
        </span>{/if}
      {#each SERVER_ITEMS as item (item.section)}
        <NavItem
          href={serverHref(item.section)}
          icon={item.icon}
          label={item.label}
          current={serverSection === item.section}
          {collapsed}
        />
      {/each}
    </div>
  </nav>
</aside>

<style>
  /* The window's height, pinned while the page scrolls: the nav list is its
     own scroller, so a link clicked low in it keeps its place when the page
     goes back to the top. On a phone the shell's drawer rule (App.svelte)
     makes it fixed instead, which also fills the window */
  aside {
    position: sticky;
    top: 0;
    align-self: flex-start;
    height: 100vh;
    height: 100dvh;
    display: flex;
    flex-direction: column;
    width: 236px;
    min-width: 236px;
    border-right: 1px solid var(--line);
    background: var(--panel);
    font-family: var(--font-mono);
    font-size: var(--t-sm);
  }
  aside.collapsed {
    width: 44px;
    min-width: 44px;
  }
  .top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.55rem 0.6rem;
    border-bottom: 1px solid var(--line);
  }
  aside.collapsed .top {
    justify-content: center;
  }
  aside.collapsed .brand {
    display: none;
  }
  .brand {
    font-weight: 600;
    color: var(--ink);
  }
  .icon {
    display: inline-flex;
    padding: 0.25rem 0.45rem;
  }
  nav {
    display: flex;
    flex-direction: column;
    padding: var(--space-2) 0;
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    overscroll-behavior: contain;
  }
  .group {
    display: flex;
    flex-direction: column;
  }
  .grouplabel {
    padding: var(--space-2) var(--space-4) var(--space-1);
    font-size: var(--t-xs);
  }
  .rule {
    border-top: 1px solid var(--line);
    margin: var(--space-2) 0;
  }
  /* The new-workspace button, a row like the links around it */
  .item {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    padding: var(--space-1) var(--space-4) var(--space-1)
      calc(var(--space-4) + var(--space-2));
    min-height: 1.95rem;
    border-radius: 0;
    font: inherit;
    width: 100%;
    text-align: left;
  }
  .noroot {
    padding: 0.35rem var(--space-4);
    font-family: var(--font-sans);
    font-size: var(--t-xs);
  }
</style>
