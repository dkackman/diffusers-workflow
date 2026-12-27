<script lang="ts">
  import { Button, FormHelperText } from 'carbon-components-svelte'
  // The dialog behind Use as input… (GA-10): the workspace's workflows that
  // take the open file's kind, one button each. It sits beside the viewer,
  // not inside its More menu, which closes (and unmounts what it holds)
  // the moment an action is chosen. The workflow list is read only while
  // the dialog is open
  import { api } from '../api'
  import { distinctLeaves, leafName } from '../names'
  import type { MediaFile } from '../media'
  import type { MediaKind } from '../mediaArguments'
  import { resource } from '../resource.svelte'
  import LoadState from '../ui/LoadState.svelte'
  import Modal from '../ui/Modal.svelte'
  import { inputTargets, useAsInput } from './useAsInput'

  // The file it was last chosen on, and whether the dialog is up
  let file = $state.raw<MediaFile | null>(null)
  let open = $state(false)

  /** Use as input… was chosen on `chosen` */
  export function show(chosen: MediaFile): void {
    file = chosen
    open = true
  }

  const kind = $derived<MediaKind | null>(
    file?.kind === 'image' || file?.kind === 'video' ? file.kind : null,
  )
  const article = $derived(kind === 'image' ? 'an' : 'a')

  // Closed holds undefined, which LoadState reads as nothing held: null
  // would count as a list, and say no workflow takes it while loading
  const catalog = resource(
    () => (open ? api.listWorkflows() : Promise.resolve(undefined)),
    { watch: ['workflows'] },
  )
  const targets = $derived(
    kind && catalog.data ? inputTargets(catalog.data.details, kind) : [],
  )
  // Two workflows of one leaf in different folders keep the folders that
  // tell them apart
  const shown = $derived(distinctLeaves(targets.map((t) => t.workflow)))

  function choose(target: { workflow: string; variable: string }) {
    if (!file) return
    open = false
    useAsInput(target, file.name)
  }
</script>

{#if file && kind}
  <Modal bind:open label={`Use ${leafName(file.name)} as input`}>
    <LoadState of={catalog} label="the workflows" quiet={false}>
      {#if targets.length}
        <FormHelperText>
          Workflows in this workspace that take {article}
          {kind}:
        </FormHelperText>
        <ul class="targets">
          {#each targets as target (target.workflow)}
            <li>
              <Button
                kind="tertiary"
                size="small"
                onclick={() => choose(target)}
                title={`${target.workflow} fills ${target.variable} with this file`}
              >
                {shown.get(target.workflow)}
              </Button>
              <span class="muted"><code>{target.variable}</code></span>
            </li>
          {/each}
        </ul>
      {:else}
        <FormHelperText>
          No workflow in this workspace takes {article}
          {kind}.
        </FormHelperText>
      {/if}
    </LoadState>
    {#snippet footer()}
      <Button kind="secondary" onclick={() => (open = false)}>Cancel</Button>
    {/snippet}
  </Modal>
{/if}

<style>
  .targets {
    list-style: none;
    margin: var(--cds-spacing-03) 0 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--cds-spacing-02);
  }
  .targets li {
    display: flex;
    align-items: center;
    gap: var(--cds-spacing-03);
  }
</style>
