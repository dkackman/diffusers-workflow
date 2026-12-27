<script lang="ts">
  import { fromAction } from 'svelte/attachments'
  import { MediaQuery } from 'svelte/reactivity'
  import {
    Button,
    Content,
    Header,
    HeaderAction,
    HeaderGlobalAction,
    HeaderPanelLink,
    HeaderPanelLinks,
    HeaderUtilities,
    InlineLoading,
    Link,
    Meter,
    NotificationQueue,
    SkipToContent,
  } from 'carbon-components-svelte'
  import { startStatusPoll } from './lib/statusPoll'
  import { connection, quietWord } from './lib/connection.svelte'
  import ConnectionBanner from './lib/ui/ConnectionBanner.svelte'
  import { cardReadings, meterText, meterTitle } from './lib/cardMemory'
  import Book from 'carbon-icons-svelte/lib/Book.svelte'
  import Json from 'carbon-icons-svelte/lib/Json.svelte'
  import Keyboard from 'carbon-icons-svelte/lib/Keyboard.svelte'
  import Password from 'carbon-icons-svelte/lib/Password.svelte'
  import TreeView from 'carbon-icons-svelte/lib/TreeView.svelte'
  import Help from 'carbon-icons-svelte/lib/Help.svelte'
  import Asleep from 'carbon-icons-svelte/lib/Asleep.svelte'
  import Screen from 'carbon-icons-svelte/lib/Screen.svelte'
  import Light from 'carbon-icons-svelte/lib/Light.svelte'
  import { followFullscreen } from './lib/confirm.svelte'
  import { tick, untrack } from 'svelte'
  import { useQueue } from './lib/toast'
  import { placeScroll, route, stopRestore } from './lib/router.svelte'
  import { isEditable } from './lib/editable'
  import { runningIds } from './lib/jobWatch'
  import { jobHref } from './lib/routes'
  import {
    alertMode,
    clearEndedMark,
    followJobs,
    unlockChime,
  } from './lib/finishAlert'
  import { alerts } from './lib/alerts.svelte'
  import { cycleTheme, initialTheme, themeLabel, type Theme } from './lib/theme'
  import { searchOnSlash } from './lib/pageFrame.svelte'
  import { storageGet, storageSet } from './lib/storage'
  import Sidebar from './lib/Sidebar.svelte'
  import KeyboardHelp from './lib/KeyboardHelp.svelte'
  import StatusPopover from './lib/StatusPopover.svelte'
  import TokenPopover from './lib/TokenPopover.svelte'
  import AlertToggle from './lib/AlertToggle.svelte'
  import ConfirmDialog from './lib/ui/ConfirmDialog.svelte'
  import WorkflowsPage from './lib/pages/WorkflowsPage.svelte'
  import LazyPage from './lib/ui/LazyPage.svelte'
  import NotFoundPage from './lib/pages/NotFoundPage.svelte'
  import JobsPage from './lib/pages/JobsPage.svelte'
  import RequestsPage from './lib/pages/RequestsPage.svelte'
  import PromptsPage from './lib/pages/PromptsPage.svelte'
  import GalleryPage from './lib/pages/GalleryPage.svelte'
  import OverviewPage from './lib/pages/OverviewPage.svelte'
  import AssetsPage from './lib/pages/AssetsPage.svelte'

  // Fetched when first opened, so a first load carries the pages people land
  // on and not the editors' or the server's (e2e/performance.spec.ts)
  const requestPage = () => import('./lib/pages/RequestRoute.svelte')
  const jobPage = () => import('./lib/pages/JobPage.svelte')
  const workflowPage = () => import('./lib/pages/WorkflowPage.svelte')
  const editorPage = () => import('./lib/pages/EditorPage.svelte')
  const promptEditorPage = () => import('./lib/pages/PromptEditorPage.svelte')
  const comparePage = () => import('./lib/pages/ComparePage.svelte')
  const modelsPage = () => import('./lib/pages/ModelsPage.svelte')
  const connectPage = () => import('./lib/pages/ConnectPage.svelte')
  const systemPage = () => import('./lib/pages/SystemPage.svelte')
  const schemaPage = () => import('./lib/pages/SchemaPage.svelte')
  const activityPage = () => import('./lib/pages/ActivityPage.svelte')

  const health = $derived(connection.health)
  let helpOpen = $state(false)
  let statusOpen = $state(false)
  let tokenOpen = $state(false)
  let linksOpen = $state(false)
  const currentJob = $derived(health?.current_job ?? null)
  // One job per card: with more than one running, the chip cannot link to
  // them all, so it joins the status trigger and the popover lists each
  const running = $derived(health ? runningIds(health) : [])
  // The meter's name keeps the count its visible text may drop.
  const meterState = (n: number) =>
    n > 1 ? `${n} jobs running` : n === 1 ? '1 job running' : 'idle'
  const statusLabel = $derived(
    running.length > 1
      ? `${running.length} jobs running - server & worker status`
      : 'server & worker status',
  )
  const view = $derived(route.view)

  // The tab title and the finish alert (finishAlert.ts)
  const onItsPage = (id: string) =>
    view.kind === 'ws' && view.section === 'jobs' && view.rest[0] === id

  $effect(() => {
    const back = clearEndedMark
    // A chime may only play after a gesture; after a reload the first
    // click anywhere is that gesture
    const unlock = () => {
      if (alerts.on && alertMode() === 'chime') unlockChime()
    }
    document.addEventListener('visibilitychange', back)
    window.addEventListener('pointerdown', unlock, { once: true })
    return () => {
      document.removeEventListener('visibilitychange', back)
      window.removeEventListener('pointerdown', unlock)
    }
  })

  function onKeydown(event: KeyboardEvent) {
    if (event.key === '?' && !isEditable(event.target)) {
      event.preventDefault()
      helpOpen = true
    } else if (event.key === '/') {
      searchOnSlash(event)
    }
  }

  // The one timer that keeps going while the tab is hidden (statusPoll.ts);
  // each reading it lands moves the watched jobs on
  $effect(() => startStatusPoll())
  $effect(() => {
    const info = health
    untrack(
      () => void followJobs(info, { onItsPage, alertsOn: () => alerts.on }),
    )
  })

  let theme = $state<Theme>(initialTheme())
  // one meter bar per card, from the per-card readings; the top level of
  // /api/memory is only the first card's
  const metered = $derived(
    cardReadings(connection.memory).filter(
      (c) => c.available && c.pct !== null,
    ),
  )

  // The nav stands beside the page on a wide window, as it was last left;
  // under Carbon's breakpoint it is an overlay that starts shut. Carbon's
  // Header shuts it as the window crosses that line, before `wide` has
  // moved: only a press on the menu button finds the two agreeing, and only
  // that is remembered (storage.ts namespaces the key: 'dw-sidebar')
  const beside = window.matchMedia('(min-width: 1056px)')
  let wide = $state(false)
  const phone = new MediaQuery('max-width: 672px')
  let navOpen = $state(false)
  $effect(() => {
    const apply = () => {
      wide = beside.matches
      navOpen = wide && !storageGet<boolean>('sidebar', false)
    }
    apply()
    beside.addEventListener('change', apply)
    return () => beside.removeEventListener('change', apply)
  })
  function setNav(open: boolean) {
    navOpen = open
    if (wide && beside.matches) storageSet('sidebar', !open)
    // laid over the page, it takes the keyboard with it
    else if (open)
      void tick().then(() =>
        document.querySelector<HTMLElement>('#sidebar a[href]')?.focus(),
      )
  }
  // One Escape puts the overlaid nav away. Carbon's would first fold the
  // workspace the focus is in; a name being typed there keeps its own
  function shutNav(event: KeyboardEvent) {
    if (event.key !== 'Escape' || !navOpen || wide) return
    if (isEditable(event.target)) return
    const nav = document.getElementById('sidebar')
    if (!nav?.contains(event.target as Node)) return
    event.stopPropagation()
    setNav(false)
    document.querySelector<HTMLElement>('.bx--header__menu-trigger')?.focus()
  }
  let queue = $state<NotificationQueue | null>(null)
  $effect(() => {
    useQueue(queue)
    return () => useQueue(null)
  })
  function skipTo(event: Event) {
    // the router reads the hash, so the link must not navigate
    event.preventDefault()
    document.getElementById('main')?.focus()
  }
  $effect(() => {
    // any navigation closes the overlaid nav and the popovers; the router places
    // the page - the top for a new path, where it was left on Back, unmoved by a query
    void route.parts
    statusOpen = tokenOpen = helpOpen = linksOpen = false
    untrack(() => {
      if (!wide) navOpen = false
      placeScroll()
    })
  })
  // a restore still waiting on a slow list ends with the shell
  $effect(() => stopRestore)
  // An editor takes the window's whole width
  const full = $derived(
    (view.kind === 'ws' && view.section === 'edit') ||
      (view.kind === 'shared' && view.section === 'prompt-edit'),
  )
</script>

<svelte:window onkeydown={onKeydown} onkeydowncapture={shutNav} />

<!-- The nav carries where you can go; the header what the GPU is doing -->
<Header
  persistentHamburgerMenu
  expandedByDefault={false}
  bind:isSideNavOpen={() => navOpen, setNav}
  ariaLabelMenu={navOpen ? 'close navigation' : 'open navigation'}
  platformName={phone.current ? 'dw' : 'diffusers-workflow'}
  uiShellAriaLabel="diffusers-workflow"
  href="#/"
>
  {#snippet skipToContent()}
    <SkipToContent href="#main" onclick={skipTo}>Skip to content</SkipToContent>
  {/snippet}
  <HeaderUtilities>
    {#if running.length === 1}
      <!-- The one thing worth pinning to every page: what the GPU is doing,
       and a way straight to it. The legacy '#/jobs/<id>' form is deliberate:
       health carries no workspace for the job, so the legacy redirect plus
       JobPage's correction is how it lands under the job's own workspace -->
      <span class="running">
        <Link
          href={jobHref(running[0])}
          title="go to the job"
          aria-label="running"
        >
          <InlineLoading size="sm" description="running" />
        </Link>
      </span>
    {/if}
    <StatusPopover bind:open={statusOpen}>
      {#snippet trigger()}
        <Button
          kind="ghost"
          onclick={() => (statusOpen = !statusOpen)}
          title={metered.length
            ? meterTitle(metered) || 'VRAM allocated'
            : 'server & worker status'}
          aria-label={metered.length
            ? `${meterState(running.length)}, server & worker status, ${meterText(metered)}`
            : statusLabel}
          aria-expanded={statusOpen}
        >
          <span class="status">
            {#if running.length > 1}
              <InlineLoading size="sm" description="{running.length} running" />
            {:else if metered.length}
              {#if running.length === 0}<span>idle</span>{/if}
            {:else}
              {currentJob ? 'status' : quietWord(connection.state)}
            {/if}
            {#if metered.length}
              <span class="meters">
                {#each metered as card, i (card.device ?? i)}
                  <Meter
                    size="sm"
                    hideLabel
                    labelText="VRAM"
                    value={card.pct!}
                    thresholds={{ warning: 75, error: 92 }}
                  />
                {/each}
              </span>
              <span class="num vramtext">{meterText(metered)}</span>
            {/if}
          </span>
        </Button>
      {/snippet}
    </StatusPopover>
    <TokenPopover bind:open={tokenOpen}>
      {#snippet trigger()}
        <HeaderGlobalAction
          icon={Password}
          iconDescription="API token"
          aria-expanded={tokenOpen}
          onclick={() => (tokenOpen = !tokenOpen)}
        />
      {/snippet}
    </TokenPopover>
    <AlertToggle />
    <HeaderGlobalAction
      icon={theme === 'light' ? Light : theme === 'dark' ? Asleep : Screen}
      iconDescription={themeLabel(theme)}
      onclick={() => (theme = cycleTheme(theme))}
    />
    <HeaderAction
      bind:isOpen={linksOpen}
      icon={Help}
      iconDescription="Help"
      tooltipAlignment="end"
    >
      <HeaderPanelLinks>
        <HeaderPanelLink icon={Keyboard} onclick={() => (helpOpen = true)}>
          Keyboard shortcuts
        </HeaderPanelLink>
        <HeaderPanelLink
          icon={Book}
          href="https://github.com/dkackman/diffusers-workflow#documentation"
          target="_blank"
        >
          Documentation on GitHub
        </HeaderPanelLink>
        <HeaderPanelLink icon={TreeView} href="#/server/schema">
          Workflow schema
        </HeaderPanelLink>
        <HeaderPanelLink icon={Json} href="/docs" target="_blank">
          API reference (OpenAPI)
        </HeaderPanelLink>
      </HeaderPanelLinks>
    </HeaderAction>
  </HeaderUtilities>
</Header>
<Sidebar bind:open={navOpen} />

<Content id="main" tabindex={-1}>
  <ConnectionBanner ontoken={() => (tokenOpen = true)} />
  <div class={['page', { full }]}>
    {#if view.kind === 'missing'}<NotFoundPage />
    {:else if view.kind === 'server'}
      {#if view.section === 'schema'}<LazyPage load={schemaPage} props={{}} />
      {:else if view.section === 'models'}
        <LazyPage
          load={modelsPage}
          props={{
            tab: view.rest[0] === 'downloaded' ? 'downloaded' : 'preferences',
          }}
        />
      {:else if view.section === 'activity'}<LazyPage
          load={activityPage}
          props={{}}
        />
      {:else if view.section === 'connect'}<LazyPage
          load={connectPage}
          props={{}}
        />
      {:else}<LazyPage load={systemPage} props={{}} />{/if}
    {:else if view.kind === 'shared'}
      {#if view.section === 'prompts'}<PromptsPage />
      {:else if view.section === 'prompt-edit'}<LazyPage
          load={promptEditorPage}
          props={{ name: view.rest.join('/') }}
        />
      {:else if view.section === 'assets'}<AssetsPage shared />
      {:else if view.rest.length}<LazyPage
          load={workflowPage}
          props={{ name: view.rest.join('/') }}
        />
      {:else}<WorkflowsPage examples />{/if}
    {:else if view.section === 'overview'}<OverviewPage />
    {:else if view.section === 'gallery'}<GalleryPage />
    {:else if view.section === 'compare'}<LazyPage
        load={comparePage}
        props={{ names: view.rest }}
      />
    {:else if view.section === 'assets'}<AssetsPage />
    {:else if view.section === 'edit'}<LazyPage
        load={editorPage}
        props={{ name: view.rest.join('/') }}
      />
    {:else if view.section === 'jobs' && view.rest[0]}<LazyPage
        load={jobPage}
        props={{ jobId: view.rest[0] }}
      />
    {:else if view.section === 'jobs'}<JobsPage />
    {:else if view.section === 'requests' && view.rest[0]}<LazyPage
        load={requestPage}
        props={{ requestId: view.rest[0] }}
      />
    {:else if view.section === 'requests'}<RequestsPage />
    {:else if view.section === 'workflows' && view.rest.length}<LazyPage
        load={workflowPage}
        props={{ name: view.rest.join('/') }}
      />
    {:else}<WorkflowsPage />{/if}
  </div>
</Content>

<div {@attach fromAction(followFullscreen)}>
  <NotificationQueue
    bind:this={queue}
    position="bottom-right"
    zIndex={9500}
    maxNotifications={6}
  />
</div>
<ConfirmDialog />

<KeyboardHelp bind:open={helpOpen} />

<style>
  .running {
    display: flex;
    align-items: center;
    padding: 0 var(--cds-spacing-03);
  }
  .status {
    display: flex;
    align-items: center;
    gap: var(--cds-spacing-03);
    white-space: nowrap;
  }
  .meters {
    display: grid;
    gap: var(--cds-spacing-01);
    width: 4rem;
  }
  .page {
    max-width: 82rem;
    margin: 0 auto;
  }
  .page.full {
    max-width: none;
  }
  /* Where the nav lies over the page it takes no room, not even while a
     window made narrower has yet to shut it */
  @media (max-width: 1055.98px) {
    :global(.bx--side-nav.bx--side-nav--expanded.bx--side-nav ~ #main) {
      margin-inline-start: 0;
    }
  }
  @media (max-width: 672px) {
    .meters,
    .vramtext {
      display: none;
    }
  }
</style>
