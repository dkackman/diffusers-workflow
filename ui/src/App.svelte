<script lang="ts">
  import { fromAction } from 'svelte/attachments'
  import { MediaQuery } from 'svelte/reactivity'
  import { setLucideProps } from '@lucide/svelte'
  import { Button } from './lib/kit/button'
  import { Progress } from './lib/kit/progress'
  import * as Nav from './lib/kit/sidebar'
  import { Toaster } from './lib/kit/sonner'
  import { startStatusPoll } from './lib/statusPoll'
  import { connection, quietWord } from './lib/connection.svelte'
  import ConnectionBanner from './lib/ui/ConnectionBanner.svelte'
  import { cardReadings, meterText, meterTitle } from './lib/cardMemory'
  import KeyRound from '@lucide/svelte/icons/key-round'
  import Moon from '@lucide/svelte/icons/moon'
  import Monitor from '@lucide/svelte/icons/monitor'
  import Sun from '@lucide/svelte/icons/sun'
  import { followFullscreen } from './lib/confirm.svelte'
  import { untrack } from 'svelte'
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
  import {
    cycleTheme,
    followSystem,
    initialTheme,
    themeLabel,
    type Theme,
  } from './lib/theme'
  import { pageFrame, searchOnSlash } from './lib/pageFrame.svelte'
  import { storageGet, storageSet } from './lib/storage'
  import Sidebar from './lib/Sidebar.svelte'
  import Breadcrumb from './lib/Breadcrumb.svelte'
  import HelpMenu from './lib/HelpMenu.svelte'
  import NavToggle from './lib/NavToggle.svelte'
  import KeyboardHelp from './lib/KeyboardHelp.svelte'
  import StatusPopover from './lib/StatusPopover.svelte'
  import TokenPopover from './lib/TokenPopover.svelte'
  import AlertToggle from './lib/AlertToggle.svelte'
  import ConfirmDialog from './lib/ui/ConfirmDialog.svelte'
  import WorkflowsPage from './lib/pages/WorkflowsPage.svelte'
  import IconButton from './lib/ui/IconButton.svelte'
  import Working from './lib/ui/Working.svelte'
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
  $effect(() => followSystem(() => theme))
  setLucideProps({ size: 16 })
  // one meter bar per card, from the per-card readings; the top level of
  // /api/memory is only the first card's
  const metered = $derived(
    cardReadings(connection.memory).filter(
      (c) => c.available && c.pct !== null,
    ),
  )

  // Whole on a wide window, as it was last left; on a narrower one it starts
  // as a rail of icons, and only a press on a wide window is remembered
  // (storage.ts namespaces the key: 'dw-sidebar')
  const wide = new MediaQuery('min-width: 1056px')
  let navOpen = $derived(wide.current && !storageGet<boolean>('sidebar', false))
  function setNav(open: boolean) {
    navOpen = open
    if (wide.current) storageSet('sidebar', !open)
  }
  const vramTone = (pct: number) =>
    pct >= 92
      ? '**:data-[slot=progress-indicator]:bg-destructive'
      : pct >= 75
        ? '**:data-[slot=progress-indicator]:bg-warning'
        : ''
  function skipTo(event: Event) {
    // the router reads the hash, so the link must not navigate
    event.preventDefault()
    document.getElementById('main')?.focus()
  }
  $effect(() => {
    // any navigation closes the popovers; the router places
    // the page - the top for a new path, where it was left on Back, unmoved by a query
    void route.parts
    statusOpen = tokenOpen = helpOpen = linksOpen = false
    untrack(() => placeScroll())
  })
  // a restore still waiting on a slow list ends with the shell
  $effect(() => stopRestore)
  // An editor takes the window's whole width
  const full = $derived(
    (view.kind === 'ws' && view.section === 'edit') ||
      (view.kind === 'shared' && view.section === 'prompt-edit'),
  )
</script>

<svelte:window onkeydown={onKeydown} />

<a
  href="#main"
  onclick={skipTo}
  class="bg-background sr-only z-50 rounded-md border px-3 py-2 focus:not-sr-only focus:fixed focus:top-2 focus:left-2"
>
  Skip to content
</a>
<!-- The nav carries where you can go; the header what the GPU is doing -->
<Nav.Provider bind:open={() => navOpen, setNav} style="--sidebar-width: 14rem">
  <Sidebar />
  <div class="flex min-w-0 flex-1 flex-col">
    <header
      class="bg-background sticky top-0 z-10 flex h-12 items-center gap-2 border-b px-3 md:px-4"
    >
      <NavToggle />
      <span class="bg-border mr-1 h-4 w-px"></span>
      <Breadcrumb back={pageFrame.back} />
      <div class="ml-auto flex shrink-0 items-center gap-0.5">
        {#if running.length === 1}
          <!-- The one thing worth pinning to every page: what the GPU is doing,
       and a way straight to it. The legacy '#/jobs/<id>' form is deliberate:
       health carries no workspace for the job, so the legacy redirect plus
       JobPage's correction is how it lands under the job's own workspace -->
          <Button
            variant="ghost"
            size="sm"
            href={jobHref(running[0])}
            title="go to the job"
            aria-label="running"
          >
            <Working label="running" />
          </Button>
        {/if}
        <StatusPopover bind:open={statusOpen}>
          {#snippet trigger()}
            <Button
              variant="ghost"
              size="sm"
              class="text-muted-foreground"
              onclick={() => (statusOpen = !statusOpen)}
              title={metered.length
                ? meterTitle(metered) || 'VRAM allocated'
                : 'server & worker status'}
              aria-label={metered.length
                ? `${meterState(running.length)}, server & worker status, ${meterText(metered)}`
                : statusLabel}
              aria-expanded={statusOpen}
            >
              {#if running.length > 1}
                <Working label="{running.length} running" />
              {:else if metered.length}
                {#if running.length === 0}<span>idle</span>{/if}
              {:else}
                {currentJob ? 'status' : quietWord(connection.state)}
              {/if}
              {#if metered.length}
                <span class="meters grid w-14 gap-0.5 max-md:hidden">
                  {#each metered as card, i (card.device ?? i)}
                    <Progress
                      aria-label="VRAM"
                      value={card.pct!}
                      class={vramTone(card.pct!)}
                    />
                  {/each}
                </span>
                <span class="num text-xs max-md:hidden">
                  {meterText(metered)}
                </span>
              {/if}
            </Button>
          {/snippet}
        </StatusPopover>
        <TokenPopover bind:open={tokenOpen}>
          {#snippet trigger()}
            <IconButton
              icon={KeyRound}
              label="API token"
              aria-expanded={tokenOpen}
              onclick={() => (tokenOpen = !tokenOpen)}
            />
          {/snippet}
        </TokenPopover>
        <AlertToggle />
        <IconButton
          icon={theme === 'light' ? Sun : theme === 'dark' ? Moon : Monitor}
          label={themeLabel(theme)}
          onclick={() => (theme = cycleTheme(theme))}
        />
        <HelpMenu bind:open={linksOpen} onshortcuts={() => (helpOpen = true)} />
      </div>
    </header>
    <main
      id="main"
      tabindex="-1"
      class="w-full min-w-0 flex-1 space-y-4 p-4 outline-none md:p-6"
    >
      <ConnectionBanner ontoken={() => (tokenOpen = true)} />
      <div class={['page mx-auto', full ? '' : 'max-w-6xl']}>
        {#if view.kind === 'missing'}<NotFoundPage />
        {:else if view.kind === 'server'}
          {#if view.section === 'schema'}<LazyPage
              load={schemaPage}
              props={{}}
            />
          {:else if view.section === 'models'}
            <LazyPage
              load={modelsPage}
              props={{
                tab:
                  view.rest[0] === 'downloaded' ? 'downloaded' : 'preferences',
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
    </main>
  </div>
</Nav.Provider>

<!-- An open dialog stops presses on the rest of the page, but not on a toast's
     Undo -->
<div class="pointer-events-auto" {@attach fromAction(followFullscreen)}>
  <Toaster position="bottom-right" closeButton {theme} duration={4000} />
</div>
<ConfirmDialog />

<KeyboardHelp bind:open={helpOpen} />
