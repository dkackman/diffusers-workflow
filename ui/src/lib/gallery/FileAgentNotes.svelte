<script lang="ts">
  import { Select, SelectItem } from 'carbon-components-svelte'
  import LinkedNotes from '../request/LinkedNotes.svelte'
  import { LinkedRequest } from '../request/linkedRequest.svelte'
  import type { GalleryLinkedJob, LedgerNote } from '../types'

  // The gallery file's notes for the agent: one box per take that
  // published the file. A file a step-cache hit republished belongs to more
  // than one take, so the user says which first; a file no take of a
  // request item published has no box. The page keys the aside by file, so
  // the chosen take starts over with each one
  let {
    file,
    linkedJobs,
    workspace,
  }: {
    /** The file, as the gallery names it */
    file: string
    /** The metadata's linked_jobs, newest first */
    linkedJobs: GalleryLinkedJob[]
    workspace: string
  } = $props()

  const takes = $derived(linkedJobs.filter((job) => job.item))
  let chosen = $state('')
  const take = $derived(
    takes.length === 1
      ? takes[0]
      : (takes.find((job) => job.id === chosen) ?? null),
  )
  const takeLabel = (job: GalleryLinkedJob) =>
    `take ${job.attempt ?? '?'} of item ${job.item}`

  const requestId = $derived(take?.request)
  const linked = $derived(
    requestId ? new LinkedRequest(workspace, requestId) : null,
  )
  $effect(() => {
    void linked?.read()
  })
  const aboutFile = (note: LedgerNote) =>
    (note.refs ?? []).some((ref) => ref.output === file)
</script>

{#if takes.length > 1}
  <Select labelText="Note for the agent about" size="sm" bind:selected={chosen}>
    <SelectItem value="" text="Which take?" />
    {#each takes as job (job.id)}
      <SelectItem value={job.id} text={takeLabel(job)} />
    {/each}
  </Select>
{/if}
{#if linked && take?.item}
  {#key take.id}
    <LinkedNotes
      {linked}
      item={take.item}
      filter={aboutFile}
      refs={[{ item: take.item, job: take.id, output: file }]}
    />
  {/key}
{/if}
