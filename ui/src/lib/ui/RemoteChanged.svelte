<script lang="ts">
  import Notice from './Notice.svelte'
  import type { Snippet } from 'svelte'
  import { Button } from 'carbon-components-svelte'
  // Above an editor whose document or note changed on the server under
  // unsaved edits (DocumentEditor.watchRemote, NoteEditor): say so, and offer both ways on.
  // Not a dialog - the edits stay in reach, and Keep mine leaves the
  // conflict to Save's stale_write question. Keep mine is the filled
  // button: Load theirs throws the unsaved edits away, so it is the outlined
  // one, in the danger colour. A file deleted on
  // the server has no theirs to load: the banner says so, and Save (which
  // creates it again) or leaving are the ways on
  let {
    label,
    when = 'since you opened it',
    theirs = 'Load theirs',
    gone = false,
    children,
    ontheirs,
    onmine,
  }: {
    label: string
    /** When it changed: "changed {when}, in another tab or by an agent" */
    when?: string
    /** The button that takes the server's version */
    theirs?: string
    /** What the server has now */
    children?: Snippet
    gone?: boolean
    ontheirs: () => void
    onmine: () => void
  } = $props()

  const GONE =
    'was deleted on the server. Save to write it back, or leave to discard your edits.'
</script>

<Notice
  kind="warning"
  role="status"
  title={gone
    ? `${label} ${GONE}`
    : `${label} changed ${when}, in another tab or by an agent`}
>
  {@render children?.()}
  {#if !gone}
    <div class="ways">
      <Button kind="danger-tertiary" size="small" onclick={ontheirs}>
        {theirs}
      </Button>
      <Button size="small" onclick={onmine}>Keep mine</Button>
    </div>
  {/if}
</Notice>

<style>
  .ways {
    display: flex;
    flex-wrap: wrap;
    gap: var(--cds-spacing-03);
    margin-top: var(--cds-spacing-03);
  }
</style>
