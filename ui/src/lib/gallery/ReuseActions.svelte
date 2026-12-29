<script lang="ts">
  import { Button } from '../kit/button'
  import IconButton from '../ui/IconButton.svelte'
  // The viewer's actions that take an output further, shared by the Gallery
  // and the job page: its star, Save as asset, Use as input… (a picture or
  // a clip) and the reference a workflow argument takes. Each page runs
  // the star and the save through its own action()
  import Bookmark from '@lucide/svelte/icons/bookmark'
  import ImagePlus from '@lucide/svelte/icons/image-plus'
  import Star from '@lucide/svelte/icons/star'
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

<IconButton
  icon={Star}
  title={starred === null
    ? 'Reading whether this file is starred'
    : starred
      ? 'Starred. Press S to unstar'
      : 'Star this file (S)'}
  onclick={() => starred !== null && onstar()}
  aria-disabled={starred === null}
  aria-pressed={starred ?? undefined}
  label="Star"
/>
<Button
  variant="outline"
  size="sm"
  onclick={() => !saving && onsave()}
  aria-disabled={saving}
  title="Save this file to the asset library, under a name later workflows can use"
>
  <Bookmark />
  Save as asset
</Button>
{#if file.kind === 'image' || file.kind === 'video'}
  <Button
    variant="outline"
    size="sm"
    onclick={onuse}
    title="Open a workflow of this workspace with this file filled in"
  >
    <ImagePlus />
    Use as input…
  </Button>
{/if}
<ReferenceChip prefix={OUTPUT} name={file.name} />
