<script lang="ts">
  import { Button, FormHelperText, Stack } from 'carbon-components-svelte'
  import Copy from 'carbon-icons-svelte/lib/Copy.svelte'
  import Play from 'carbon-icons-svelte/lib/Play.svelte'
  import Edit from 'carbon-icons-svelte/lib/Edit.svelte'
  import TrashCan from 'carbon-icons-svelte/lib/TrashCan.svelte'
  import DownloadLink from '../DownloadLink.svelte'
  import JsonEditor from '../editor/JsonEditor.svelte'
  import VariablesForm from '../editor/VariablesForm.svelte'
  import {
    attentionBackendVariables,
    constraintHints,
    requiredVariables,
  } from '../editor'
  import { api } from '../api'
  import { goCarrying, goWs, route } from '../router.svelte'
  import { leafOf } from '../grouping'
  import { SECTION_LABELS, fileHref, sharedHref, wsHref } from '../routes'
  import { outputMedia } from '../media'
  import OutputTile from '../ui/OutputTile.svelte'
  import { workspace } from '../workspace.svelte'
  import { loadPromptLibrary } from '../promptlib.svelte'
  import { observedText, observedTitle } from '../observed'
  import { costBasisWords, costFigure, costMeasuredOn } from '../cost'
  import { action } from '../action.svelte'
  import { destroyConfirm } from '../destructive'
  import type { WorkflowDefinition } from '../types'
  import ClampedText from '../ui/ClampedText.svelte'
  import { onDestroy, untrack } from 'svelte'
  import { resource } from '../resource.svelte'
  import LoadState from '../ui/LoadState.svelte'
  import Panel from '../Panel.svelte'
  import PageHeader from '../ui/PageHeader.svelte'
  import { placeFindings } from '../findings'
  import { RunCheck, verdictOf } from '../runCheck.svelte'
  import RunCheckPanel from '../workflow/RunCheckPanel.svelte'
  import { rungKey, rungsOf, TIER_VARIABLE } from '../preferences'
  import EnhanceDialog from '../workflow/EnhanceDialog.svelte'
  import * as form from '../workflow/runForm'
  import RemoteNotice from '../ui/RemoteNotice.svelte'
  import Time from '../ui/Time.svelte'

  let { name }: { name: string } = $props()

  let overrides = $state<Record<string, string>>({})
  /** Collapsed by default: this page is where you set variables and run,
   * and a 520px read-only editor between the form and the rest of the page
   * pushed the actual work off the screen. Edit opens the real one. */
  let showJson = $state(false)

  /** The definition, with where it was read from and whether it is the
   * user's to change - an examples or builtin source is read-only. Both
   * come back on `getWorkflow` itself, off the response headers, so there
   * is no separate `listWorkflows` round trip just to learn them. Held only
   * while it is this name's. Keyed by name, so a write from elsewhere marks
   * it changed and the page says so */
  const read = resource(
    async () => {
      const wanted = name
      return { name: wanted, ...(await api.getWorkflow(wanted)) }
    },
    { watch: ['workflows'], rows: (d) => [[d.name, d.definition]] },
  )
  const fetched = $derived(read.data?.name === name ? read.data : null)
  const workflow = $derived<WorkflowDefinition | null>(
    fetched?.definition ?? null,
  )
  const origin = $derived(fetched?.origin ?? '')
  const writable = $derived(fetched?.writable ?? true)
  /** What this workflow has already made, newest first - the same proof the
   * catalog card shows, in the place where you decide whether to run it
   * again. A run writes to <outputs>/<identity>/<run id>/, and the gallery
   * reports that identity as `folder`, so this workflow's name matches its
   * outputs directly - and the server narrows to it: only the newest six
   * of this folder are read, not the whole listing. */
  const PROOFS = 6
  const proofRead = resource(
    async () => {
      const wanted = name
      const result = await api.gallery(undefined, undefined, undefined, {
        folder: wanted,
        limit: PROOFS,
      })
      return {
        name: wanted,
        workspace: result.workspace,
        files: result.files.slice(0, PROOFS),
      }
    },
    { watch: ['gallery'] },
  )
  const proofs = $derived(
    proofRead.data?.name === name ? proofRead.data.files : [],
  )
  // The listing's own workspace: each proof's thumbnail and link name it
  const proofHome = $derived(proofRead.data?.workspace ?? workspace.current)
  /** The catalog card: this server's own measured run time for the
   * workflow, and the maintainer's figure - "a maintainer's figure: about 3 min
   * · 22 GB VRAM, measured on <card> at steps=30". Null when the card has
   * no cost - never "unknown cost". */
  const catalog = resource(() => api.listWorkflows({ inputs: true }), {
    watch: ['workflows'],
  })
  const card = $derived(catalog.data?.details?.[name])
  const observed = $derived(
    (card?.observed as Record<string, unknown> | undefined) ?? null,
  )
  const curated = $derived.by(() => {
    const measured = card?.cost?.[0]
    if (!measured || !card) return null
    const basis = costBasisWords(catalog.data?.cost_basis)
    const figure = `${costFigure(measured)}, ${costMeasuredOn(card.cost, card.cost_drivers)}`
    return basis ? `${basis}: ${figure}` : figure
  })

  /** What each tier of the one preference key the workflow composes runs
   * on this host (#1762): the server's own resolution, read beside the
   * form. Its store has no change kind; the catalog and the model cache
   * are what move a pick. A failed read shows no rungs, and the tier
   * dropdown works as before */
  const preferenceKey = $derived(workflow ? rungKey(workflow) : null)
  const preferenceRead = resource(
    async () => {
      const key = preferenceKey
      if (!key) return null
      return { key, read: await api.getPreferences({ key, resolve: true }) }
    },
    { watch: ['workflows', 'models'] },
  )
  const rungs = $derived.by(() => {
    const held = preferenceRead.data
    if (!held || held.key !== preferenceKey || preferenceRead.error) return null
    return {
      selector: TIER_VARIABLE,
      list: rungsOf(held.read, held.key),
      fallback: held.read.default_tier,
    }
  })

  let restored = $state(false)
  let enhancing = $state('') // the variable whose Enhance dialog is open
  let seeded = '' // the draft key (workspace and name) held in `overrides`
  const saver = new form.DraftSaver()
  // What the form opened with, to tell a prefill from what was typed
  let opened: Pick<
    ReturnType<typeof form.openingValues>,
    'draft' | 'prefill'
  > = { draft: {}, prefill: {} }

  $effect(() => {
    void name
    untrack(() => {
      showJson = false
      loadPromptLibrary()
    })
  })

  $effect(() => {
    const key = form.draftKey(workspace.current, name)
    if (!workflow || seeded === key) return
    seeded = key
    untrack(() => {
      saver.flush()
      const first = form.openingValues(workspace.current, name, workflow)
      opened = first
      ;({ restored, overrides } = first)
    })
  })

  $effect(() => {
    const values = $state.snapshot(overrides)
    const key = form.draftKey(workspace.current, name)
    if (seeded === key) saver.schedule(key, form.draftValues(values, opened))
  })

  onDestroy(saver.flush)
  const resetForm = () => ((overrides = {}), (restored = false))

  const variables = $derived(Object.entries(workflow?.variables ?? {}))

  const runArguments = () =>
    form.runArguments(overrides, workflow?.variables ?? {})

  /** The check beside Run, asked about exactly what Run would send. */
  const runCheck = new RunCheck((sizes, signal) =>
    api.validate(
      { workflow_path: name, arguments: runArguments(), sizes },
      signal,
    ),
  )

  $effect(() => {
    if (!workflow) {
      runCheck.clear()
      return
    }
    // Reading every override is what makes this re-run on each change
    runCheck.changed(name, runArguments())
  })

  onDestroy(runCheck.stop)

  const placed = $derived(
    placeFindings(
      runCheck.validation,
      variables.map(([key]) => key),
    ),
  )
  const verdict = $derived(
    verdictOf(runCheck.validation, runCheck.error, placed),
  )

  /** A refused check turns Run into Fix: nothing else gates Run. Only the
   * latest answer counts: while a changed form awaits its check, the errors
   * of the last answer may be gone */
  const fixing = $derived(
    !runCheck.pending && verdict?.tone === 'bad' && verdict.issues > 0
      ? verdict.issues
      : 0,
  )

  /** Bring the first issue into view: the first field with an error, in
   * form order, else the first general finding */
  function showFirstIssue() {
    const key = variables
      .map(([k]) => k)
      .find((k) => placed.byVariable[k]?.some((f) => f.tone === 'bad'))
    const target =
      key === undefined
        ? document.getElementById('issue-0')
        : document.getElementById(`var-${key}`)
    if (!target) return
    target.scrollIntoView?.({ block: 'center' })
    if (key !== undefined) target.focus()
  }

  function newFrom() {
    if (!workflow) return
    goCarrying(['ws', workspace.current, 'edit'], {
      'dw-editor-import': JSON.stringify(workflow),
      // what the draft started from, and a file name to start with
      'dw-editor-import-from': name,
      'dw-editor-import-name': leafOf(name),
    })
  }

  const removing = action(
    async () => {
      await api.deleteWorkflow(name)
      goWs('workflows')
    },
    {
      doing: () => `delete ${name}`,
      confirm: () => destroyConfirm({ name: `${name}.json`, noun: 'workflow' }),
    },
  )
  const remove = () => removing.run()

  const running = action(
    async () => {
      const job = await api.submitJob({
        // By name, not by composed path: the server resolves a name across
        // every source it can read, so an example runs where it lives
        workflow_path: name,
        arguments: runArguments(),
      })
      goWs('jobs', job.id)
      return job
    },
    { doing: () => `run ${name}` },
  )
</script>

<!-- One filled button: Run, the thing you came here to do. Everything else
     is outlined or bare, and Delete is pushed out of reach of Run rather
     than sitting beside it. -->
<PageHeader
  title={name}
  back={route.view.kind === 'shared'
    ? { href: sharedHref('examples'), label: SECTION_LABELS.shared.examples }
    : {
        href: wsHref(workspace.current, 'workflows'),
        label: SECTION_LABELS.ws.workflows,
      }}
>
  {#if !writable}
    <span
      class="readonly muted"
      title={`read-only: this workflow comes from the ${origin} directory. Saving an edit writes a copy instead of overwriting it`}
    >
      {origin || 'read-only'}, read-only
    </span>
  {/if}
  <!-- The file's own times, exact: this is the detail you reuse from -->
  {#if card?.mtime}
    <span class="stamps muted">
      <Time at={card.mtime} mode="exact" label="changed" />
      {#if card.created}
        · <Time at={card.created} mode="exact" label="created" />
      {/if}
    </span>
  {/if}
  {#snippet actions()}
    <Button
      kind="ghost"
      size="small"
      icon={Edit}
      href={wsHref(workspace.current, 'edit', ...name.split('/'))}
      title="open this workflow in the editor"
    >
      Edit
    </Button>
    <Button
      kind="tertiary"
      size="small"
      icon={Copy}
      onclick={newFrom}
      disabled={!workflow}
      title="open a copy in the editor to save under a new name"
    >
      Duplicate
    </Button>
    <Button
      size="small"
      icon={Play}
      onclick={() => (fixing ? showFirstIssue() : void running.run())}
      disabled={running.busy || !workflow}
      aria-busy={running.busy}
      title={fixing
        ? 'Shows what would stop this job'
        : 'queue this workflow with the variables below'}
    >
      {running.busy
        ? 'Submitting…'
        : fixing
          ? `Fix ${fixing} ${fixing === 1 ? 'issue' : 'issues'}`
          : 'Run'}
    </Button>{/snippet}
</PageHeader>

<!-- The template's own figure, then what this server measured: two claims,
     each saying whose it is. The per-run figure for the values below is the
     plan in the run check -->
{#if curated || observedText(observed)}
  <div class="costs">
    {#if curated}
      <p class="curated num" aria-label="curated cost">
        {curated}
        <span class="muted">· other values re-price it in the plan</span>
      </p>
    {/if}
    {#if observedText(observed)}
      <p class="num muted" title={observedTitle(observed) ?? ''}>
        {observedText(observed)}
      </p>
    {/if}
  </div>
{/if}

<LoadState of={read} label={name} what={name}>
  {#if workflow}
    <RemoteNotice shown={read.changed.has(name)} />
    <RunCheckPanel
      {verdict}
      checking={runCheck.checking}
      plan={runCheck.validation?.plan ?? null}
      checkError={runCheck.error}
      findings={placed.general}
      author={placed.author}
    />

    {#if workflow.description}
      <div class="muted prose">
        <ClampedText text={String(workflow.description)} />
      </div>
    {/if}

    <!-- What it made last time, before you decide to make another -->
    <LoadState of={proofRead} label="what {name} made" quiet>
      {#if proofs.length}
        <div class="proofs">
          {#each proofs as proof (proof.name)}
            <OutputTile
              file={outputMedia(proof, proofHome)}
              size="strip"
              caption="none"
              href={fileHref(proofHome, 'gallery', proof.name)}
              alt={proof.label}
              title="{proof.label} — open it in the gallery"
            />
          {/each}
        </div>
      {/if}
    </LoadState>

    {#if variables.length}
      <Panel title="Variables">
        <Stack gap={5}>
          <FormHelperText>
            Leave a field blank to use the workflow's own default.
            {#if restored}
              Restored what you last typed here.
              <Button kind="ghost" size="small" onclick={resetForm}>
                Reset to defaults
              </Button>
            {/if}
          </FormHelperText>
          <VariablesForm
            mode="override"
            variables={workflow.variables ?? {}}
            bind:overrides
            idPrefix="var-"
            backendVariables={attentionBackendVariables(workflow)}
            requiredVariables={requiredVariables(workflow)}
            constraints={constraintHints(workflow)}
            presets={workflow.presets}
            findings={placed.byVariable}
            kinds={card?.inputs ?? {}}
            advanced={form.advancedVariables(workflow, card)}
            seed={form.seedVariable(workflow)}
            onenhance={(key) => (enhancing = key)}
            {rungs}
          />
        </Stack>
        {#if enhancing}
          <EnhanceDialog
            bind:open={() => !!enhancing, () => (enhancing = '')}
            idea={form.enhanceIdea(overrides, workflow, enhancing)}
            onuse={(text) => (overrides[enhancing] = text)}
          />
        {/if}
      </Panel>
    {:else}
      <p class="muted">This workflow defines no variables.</p>
    {/if}

    <!-- The definition, the file and the destructive action all live below
       the work, in that order of how often anyone wants them -->
    <div class="foot">
      <Button
        kind="ghost"
        size="small"
        onclick={() => (showJson = !showJson)}
        aria-expanded={showJson}
        title={showJson
          ? 'hide the workflow definition'
          : 'show the workflow definition'}
      >
        {showJson ? 'hide' : 'show'} JSON
      </Button>
      <DownloadLink href={api.workflowDownloadUrl(name)} />
      <span class="flex"></span>
      {#if writable}
        <Button
          kind="danger-ghost"
          size="small"
          icon={TrashCan}
          iconDescription="delete this workflow file from disk"
          onclick={remove}
        />
      {/if}
    </div>

    {#if showJson}
      <div>
        <JsonEditor
          value={JSON.stringify(workflow, null, 2)}
          readonly
          height="520px"
        />
      </div>
    {/if}
  {/if}
</LoadState>

<style>
  .stamps,
  .readonly {
    font-size: var(--cds-label-01-font-size);
  }
  .readonly {
    font-family: var(--cds-code-01-font-family);
  }
  .proofs {
    display: flex;
    flex-wrap: wrap;
    gap: var(--cds-spacing-03);
  }
  .foot {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--cds-spacing-03);
    padding-top: var(--cds-spacing-05);
    border-top: 1px solid var(--cds-border-subtle);
  }
  .costs p {
    margin: 0;
  }
</style>
