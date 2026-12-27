<script lang="ts">
  import { Button } from 'carbon-components-svelte'
  // The viewer's actions that take an output further, shared by the Gallery
  // and the job page: its star, Save as asset, Use as input… (a picture or
  // a clip) and the reference a workflow argument takes. Each page runs
  // the star and the save through its own action()
  import Bookmark from 'carbon-icons-svelte/lib/Bookmark.svelte'
  import ImageReference from 'carbon-icons-svelte/lib/ImageReference.svelte'
  import Star from 'carbon-icons-svelte/lib/Star.svelte'
  import StarFilled from 'carbon-icons-svelte/lib/StarFilled.svelte'
  import type { MediaFile } from '../media'
  import { OUTPUT } from '../references'
  import ReferenceChip from '../ui/ReferenceChip.svelte'

  let {
    file,
    starred,
    saving,
    onstar,
    onsave,
    onuse,
  }: {
    file: MediaFile
    /** Null while the file's state is still being read: the star waits */
    starred: boolean | null
    /** A save is under way */
    saving: boolean
    onstar: () => void
    onsave: () => void
    onuse: () => void
  } = $props()
</script>

<Button
  kind="ghost"
  size="small"
  icon={starred ? StarFilled : Star}
  iconDescription={starred === null
    ? 'Reading whether this file is starred'
    : starred
      ? 'Starred. Press S to unstar'
      : 'Star this file (S)'}
  onclick={() => starred !== null && onstar()}
  aria-disabled={starred === null}
  aria-pressed={starred ?? undefined}
  aria-label="Star"
/>
<Button
  kind="tertiary"
  size="small"
  icon={Bookmark}
  onclick={() => !saving && onsave()}
  aria-disabled={saving}
  title="Save this file to the asset library, under a name later workflows can use"
>
  Save as asset
</Button>
{#if file.kind === 'image' || file.kind === 'video'}
  <Button
    kind="tertiary"
    size="small"
    icon={ImageReference}
    onclick={onuse}
    title="Open a workflow of this workspace with this file filled in"
  >
    Use as input…
  </Button>
{/if}
<ReferenceChip prefix={OUTPUT} name={file.name} />
