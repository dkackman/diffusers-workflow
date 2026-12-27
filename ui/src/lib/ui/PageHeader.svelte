<script module lang="ts">
  import { route } from '../router.svelte'

  // The path the last focus answered. At load it is the path the app opened
  // on, so the first render never takes focus; a page mounted by a
  // navigation (a new path) does. Only the path changing counts: the router
  // replaces `route.parts` on any same-path hashchange too (a sidebar link, a
  // hand-edited query, Back between two queries), and a rename
  // (`renameRoute`) edits it in place; a quiet reload never touches the route
  let seen = route.parts.join('/')
  // The header that named the tab last: one leaving clears the title only
  // while it is still that one, so a page with no header is not left under
  // the name of the page before it
  let naming: object | null = null
</script>

<script lang="ts">
  // The row a page opens with: the h1 (which names the tab, and takes focus
  // after a navigation so a screen reader starts at the new page), the
  // secondary line, the count, the page's own details (`children`), the
  // filter and the actions. `back` goes to the app header's breadcrumb. A
  // `nested` header is a section of a page that has its own: an h2 that
  // neither names the tab nor takes focus
  import { tick, untrack, type Snippet } from 'svelte'
  import { refreshTitle } from '../finishAlert'
  import { pageFrame } from '../pageFrame.svelte'

  let {
    title,
    secondary,
    count,
    back,
    actions: controls,
    filter,
    children,
    nested = false,
  }: {
    title: string
    secondary?: string
    /** `of`: the whole, when `n` is only those shown: `3 of 12 files` */
    count?: { n: number; of?: number; noun: string; plural?: string }
    back?: { href: string; label: string }
    actions?: Snippet
    filter?: Snippet
    children?: Snippet
    nested?: boolean
  } = $props()

  let h1 = $state<HTMLElement | null>(null)

  const me = {}
  // Tracks `title` only: the title it writes is read back by refreshTitle
  const name = (to: string) =>
    untrack(() => {
      pageFrame.title = to
      refreshTitle()
    })
  $effect(() => {
    if (nested) return
    name(title)
    naming = me
    return () => {
      if (naming !== me) return
      naming = null
      name('')
    }
  })

  $effect(() => {
    if (nested) return
    const from = back
    pageFrame.back = from
    return () => {
      if (untrack(() => pageFrame.back?.href) === from?.href)
        pageFrame.back = undefined
    }
  })

  $effect(() => {
    const parts = route.parts
    const path = parts.join('/')
    if (nested || path === seen) return
    // After the DOM settles: the page this navigation left may still be
    // mounted when its header sees the new path, and must not take focus
    void tick().then(() => {
      if (!h1?.isConnected || parts !== route.parts || path === seen) return
      seen = path
      // the page was just placed (a restore may be under way): focus
      // must not scroll it back to the header
      h1.focus({ preventScroll: true })
    })
  })

  const counted = $derived.by(() => {
    if (!count) return ''
    const { n, of = n, noun, plural = noun + 's' } = count
    const head = of === n ? `${n}` : `${n} of ${of}`
    return `${head} ${of === 1 ? noun : plural}`
  })
</script>

<!-- Side by side but apart, so two groups of toggles do not read as one; more
     than a phone is wide go to a second line, and a long workflow path wraps
     rather than pushing it sideways -->
<div class="pagehead flex flex-wrap items-center gap-x-3 gap-y-2">
  {#if nested}
    <h2 class="wrap-anywhere">{title}</h2>
  {:else}
    <h1
      class="min-w-0 text-xl font-semibold tracking-tight wrap-anywhere outline-none"
      tabindex="-1"
      bind:this={h1}
    >
      {title}
    </h1>
  {/if}
  {#if secondary}
    <code class="secondary muted text-xs wrap-anywhere">{secondary}</code>
  {/if}
  {#if count}<span class="count muted tabular-nums">{counted}</span>{/if}
  {@render children?.()}
  {#if filter || controls}
    <div
      class="ml-auto flex max-w-full min-w-0 flex-wrap items-center justify-end gap-2 max-md:ml-0 max-md:w-full max-md:justify-start"
    >
      {@render filter?.()}
      {@render controls?.()}
    </div>
  {/if}
</div>
