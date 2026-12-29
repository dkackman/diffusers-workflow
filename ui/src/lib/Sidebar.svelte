<script lang="ts">
  import { untrack } from 'svelte'
  import * as Sidebar from './kit/sidebar'
  import Plus from '@lucide/svelte/icons/plus'
  import { route } from './router.svelte'
  import { SERVER_ITEMS, SHARED_ITEMS } from './navItems'
  import {
    SECTION_LABELS,
    serverHref,
    sharedHref,
    type SharedSection,
  } from './routes'
  import { resource } from './resource.svelte'
  import { relistWorkspaces, workspace } from './workspace.svelte'
  import NewWorkspace from './NewWorkspace.svelte'
  import WorkspaceTree from './WorkspaceTree.svelte'

  // The kit's Sidebar: beside the page, whole or as a rail of icons; over the
  // page on a phone, where going somewhere puts it away
  const nav = Sidebar.useSidebar()
  $effect(() => {
    void route.parts
    untrack(() => nav.setOpenMobile(false))
  })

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
  // held here, not in the form, so shutting the nav keeps a typed name
  let draft = $state('')
</script>

{#snippet row(
  href: string,
  item: { label: string; icon: typeof Plus },
  here: boolean,
)}
  <Sidebar.MenuItem>
    <Sidebar.MenuButton isActive={here} size="sm" class="text-sm">
      {#snippet child({ props })}
        <a
          {...props}
          {href}
          title={item.label}
          aria-current={here ? 'page' : undefined}
        >
          <item.icon />
          <span>{item.label}</span>
        </a>
      {/snippet}
    </Sidebar.MenuButton>
  </Sidebar.MenuItem>
{/snippet}

<Sidebar.Root collapsible="icon">
  <nav
    id="sidebar"
    aria-label="navigation"
    class="flex min-h-0 flex-1 flex-col"
  >
    <Sidebar.Header class="h-12 justify-center border-b px-3">
      <a
        href="#/"
        class="flex items-center gap-2 font-semibold"
        aria-label="diffusers-workflow"
      >
        <span
          class="bg-primary text-primary-foreground grid size-6 shrink-0 place-items-center rounded-md text-xs"
        >
          dw
        </span>
        <span class="truncate group-data-[collapsible=icon]:hidden">
          diffusers-workflow
        </span>
      </a>
    </Sidebar.Header>
    <Sidebar.Content>
      <Sidebar.Group role="group" aria-label="workspaces">
        <Sidebar.GroupLabel aria-hidden="true">Workspaces</Sidebar.GroupLabel>
        <WorkspaceTree />
        {#if adding}
          <NewWorkspace bind:name={draft} onclose={() => (adding = false)} />
        {:else if workspace.root}
          <Sidebar.Menu>
            <Sidebar.MenuItem>
              <Sidebar.MenuButton
                size="sm"
                class="text-muted-foreground text-sm"
                aria-label="new workspace"
                title="new workspace"
                onclick={() => {
                  draft = ''
                  adding = true
                  nav.setOpen(true)
                }}
              >
                <Plus />
                <span>New workspace</span>
              </Sidebar.MenuButton>
            </Sidebar.MenuItem>
          </Sidebar.Menu>
        {:else if workspace.listed}
          <p
            class="hint px-2 py-1 group-data-[collapsible=icon]:hidden"
            title="Start the server with --workspace <folder> to add workspaces."
          >
            New workspaces need a workspace folder
          </p>
        {/if}
      </Sidebar.Group>
      <Sidebar.Group role="group" aria-label="shared">
        <Sidebar.GroupLabel aria-hidden="true">
          {SECTION_LABELS.groups.shared}
        </Sidebar.GroupLabel>
        <Sidebar.Menu>
          {#each SHARED_ITEMS as item (item.section)}
            {@render row(
              sharedHref(item.section),
              item,
              sharedActive(item.section),
            )}
          {/each}
        </Sidebar.Menu>
      </Sidebar.Group>
      <Sidebar.Group role="group" aria-label="server">
        <Sidebar.GroupLabel aria-hidden="true">
          {SECTION_LABELS.groups.server}
        </Sidebar.GroupLabel>
        <Sidebar.Menu>
          {#each SERVER_ITEMS as item (item.section)}
            {@render row(
              serverHref(item.section),
              item,
              serverSection === item.section,
            )}
          {/each}
        </Sidebar.Menu>
      </Sidebar.Group>
    </Sidebar.Content>
  </nav>
</Sidebar.Root>
