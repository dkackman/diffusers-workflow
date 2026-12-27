<script lang="ts">
  // A file as a tile: the one place a listed file is drawn small (the
  // Gallery, the asset library, the shadowed entries). One look per kind - a
  // picture is its thumbnail, letterboxed and never cropped; a clip is its
  // poster with the play badge and its length, never a <video>, so a tile
  // never opens a stream; audio is its glyph, name and length (a cover
  // widens to hold them); text is its
  // glyph and first lines, read once when the tile is first seen. The look
  // is `.filetile` in patterns.css; the glyphs are media.ts's.
  import type { Snippet } from 'svelte'
  import Video from 'carbon-icons-svelte/lib/Video.svelte'
  import ImageIcon from 'carbon-icons-svelte/lib/Image.svelte'
  import Edit from 'carbon-icons-svelte/lib/Edit.svelte'
  import Play from 'carbon-icons-svelte/lib/Play.svelte'
  import StarFilled from 'carbon-icons-svelte/lib/StarFilled.svelte'
  import { formatDuration } from '../format'
  import { hasPicture, kindGlyph, type MediaFile } from '../media'
  import TextExcerpt from './TextExcerpt.svelte'

  let {
    file,
    size = 'grid',
    caption = 'line',
    href,
    onclick,
    active = false,
    picked = false,
    dim = false,
    alt,
    badges,
    meta,
    title,
    'aria-label': ariaLabel,
    'aria-current': ariaCurrent,
  }: {
    file: MediaFile
    size?: 'grid' | 'card' | 'strip' | 'take' | 'mini' | 'row'
    caption?: 'none' | 'line' | 'clamp'
    href?: string
    onclick?: () => void
    active?: boolean
    picked?: boolean
    dim?: boolean
    alt?: string
    badges?: Snippet
    meta?: Snippet
    /** The tile's own title and accessible name, when its content is not */
    title?: string
    'aria-label'?: string
    /** The one a picker's field holds now */
    'aria-current'?: 'true'
  } = $props()

  // A thumbnail the server could not make: the kind's glyph stands in, until
  // the tile is given another
  let broken = $state<string | null>(null)
  const picture = $derived(
    !!file.thumb && broken !== file.thumb && hasPicture(file.kind),
  )
  const duration = $derived(
    file.duration != null && file.kind !== 'image'
      ? formatDuration(file.duration)
      : '',
  )
  const noteLine = $derived(file.note ? file.note.split('\n')[0] : '')

  let face = $state<HTMLElement | null>(null)

  const classes = $derived([
    'filetile',
    `tile-${size}`,
    `caption-${caption}`,
    `kind-${file.kind}`,
  ])
</script>

{#snippet glyph()}
  <span class="tile-glyph" aria-hidden="true">
    {#if kindGlyph(file.kind)}
      {kindGlyph(file.kind)}
    {:else if file.kind === 'video'}
      <Video size={20} />
    {:else}
      <ImageIcon size={20} />
    {/if}
  </span>
{/snippet}

{#snippet body()}
  <span class="tile-media" bind:this={face}>
    {#if picture}
      <img
        class="tile-pic"
        src={file.thumb}
        alt={alt ?? file.name}
        loading="lazy"
        onerror={() => (broken = file.thumb ?? null)}
      />
    {:else if file.kind === 'audio'}
      <span class="tile-sound">
        {@render glyph()}
        <!-- The caption carries the name; this copy is for the eye -->
        <span
          class="tile-name"
          aria-hidden={caption === 'none' ? undefined : 'true'}
        >
          {file.label}
        </span>
        {#if duration}<span class="tile-length">{duration}</span>{/if}
      </span>
    {:else if file.kind === 'text'}
      <span class="tile-text">
        {@render glyph()}
        <!-- A row is a glyph; it reads nothing -->
        {#if size !== 'row'}<TextExcerpt {file} {face} />{/if}
      </span>
    {:else}
      {@render glyph()}
    {/if}
    {#if file.kind === 'video'}
      <!-- The badge says it plays; a shadowed name has no URL, since the
           server serves the file that won, so it is its film glyph alone -->
      {#if file.url}
        <span class="videobadge" aria-hidden="true"><Play /></span>
      {/if}
      {#if duration}<span class="tile-time">{duration}</span>{/if}
    {/if}
  </span>
  {#if caption !== 'none'}
    <span class="tile-caption" title={file.name}>{file.label}</span>
  {/if}
  {#if size !== 'row' && (badges || file.note || file.starred)}
    <span class="tile-marks">
      {@render badges?.()}
      {#if file.note}
        <span
          class="tile-mark note-mark"
          title={noteLine}
          aria-label="Has a note"
        >
          <Edit />
        </span>
      {/if}
      {#if file.starred}
        <span class="tile-mark star-mark" aria-label="Starred">
          <StarFilled />
        </span>
      {/if}
    </span>
  {/if}
  {#if meta && size !== 'row'}<span class="tile-meta">
      {@render meta()}
    </span>{/if}
{/snippet}

{#if href}
  <a
    class={[classes, { active, picked, dim }]}
    {href}
    {onclick}
    {title}
    aria-label={ariaLabel}
    aria-current={ariaCurrent}
  >
    {@render body()}
  </a>
{:else if onclick}
  <button
    type="button"
    class={[classes, { active, picked, dim }]}
    {onclick}
    {title}
    aria-label={ariaLabel}
    aria-current={ariaCurrent}
  >
    {@render body()}
  </button>
{:else}
  <div class={[classes, { picked, dim }]} {title} aria-label={ariaLabel}>
    {@render body()}
  </div>
{/if}
