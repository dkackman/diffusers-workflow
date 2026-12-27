<script lang="ts">
  import type { Snippet } from 'svelte'
  import {
    Button,
    SideNav,
    SideNavDivider,
    SideNavItems,
    SideNavLink,
  } from 'carbon-components-svelte'
  import Add from 'carbon-icons-svelte/lib/Add.svelte'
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

  // Carbon's SideNav: beside the page on a wide window, over it on a narrow
  // one, opened and shut by the header's menu button
  let { open = $bindable(true) }: { open?: boolean } = $props()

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

{#snippet group(name: string, title: string, rows: Snippet)}
  <li>
    <span class="heading" aria-hidden="true">{title}</span>
    <ul role="group" aria-label={name}>{@render rows()}</ul>
  </li>
{/snippet}

{#snippet workspaces()}<WorkspaceTree />{/snippet}
{#snippet sharedRows()}
  {#each SHARED_ITEMS as item (item.section)}
    <SideNavLink
      href={sharedHref(item.section)}
      icon={item.icon}
      text={item.label}
      title={item.label}
      isSelected={sharedActive(item.section)}
    />
  {/each}
{/snippet}
{#snippet serverRows()}
  {#each SERVER_ITEMS as item (item.section)}
    <SideNavLink
      href={serverHref(item.section)}
      icon={item.icon}
      text={item.label}
      title={item.label}
      isSelected={serverSection === item.section}
    />
  {/each}
{/snippet}

<SideNav id="sidebar" bind:isOpen={open} ariaLabel="navigation">
  <SideNavItems>
    {@render group('workspaces', 'Workspaces', workspaces)}
    {#if adding}
      <li>
        <NewWorkspace bind:name={draft} onclose={() => (adding = false)} />
      </li>
    {:else if workspace.root}
      <li class="new">
        <Button
          kind="ghost"
          size="small"
          icon={Add}
          aria-label="new workspace"
          onclick={() => {
            draft = ''
            adding = true
          }}
        >
          New workspace
        </Button>
      </li>
    {:else if workspace.listed}
      <li
        class="noroot muted"
        title="Start the server with --workspace <folder> to add workspaces."
      >
        New workspaces need a workspace folder
      </li>
    {/if}

    <SideNavDivider />
    {@render group('shared', SECTION_LABELS.groups.shared, sharedRows)}

    <SideNavDivider />
    {@render group('server', SECTION_LABELS.groups.server, serverRows)}
  </SideNavItems>
</SideNav>

<style>
  .heading,
  .noroot {
    display: block;
    padding: var(--cds-spacing-03) var(--cds-spacing-05) var(--cds-spacing-02);
    font-size: var(--cds-label-01-font-size);
    color: var(--cds-text-helper);
  }
</style>
