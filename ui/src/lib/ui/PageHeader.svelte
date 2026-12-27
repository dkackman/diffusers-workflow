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
  // The row a page opens with: the breadcrumb (with the page `back` names
  // last), the h1 (which names the tab,
  // and takes focus after a navigation so a screen reader starts at the new
  // page), the secondary line, the count, the page's own details
  // (`children`), the filter and the actions. A `nested` header is a
  // section of a page that has its own: an h2 that neither names the tab
  // nor takes focus
  import { tick, untrack, type Snippet } from 'svelte'
  import { PageHeader, Section } from 'carbon-components-svelte'
  import Breadcrumb from '../Breadcrumb.svelte'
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

  let header = $state<HTMLElement | null>(null)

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
    const parts = route.parts
    const path = parts.join('/')
    if (nested || path === seen) return
    // After the DOM settles: the page this navigation left may still be
    // mounted when its header sees the new path, and must not take focus
    void tick().then(() => {
      const h1 = header?.querySelector('h1')
      if (!h1?.isConnected || parts !== route.parts || path === seen) return
      seen = path
      // the page was just placed (a restore may be under way): focus
      // must not scroll it back to the header
      h1.tabIndex = -1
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

<!-- Carbon's PageHeader, its heading an h2 inside a page's own section. Its
     slots are written in place: one passed as a prop is not seen as filled -->
<Section level={nested ? 2 : 1}>
  <PageHeader
    bind:ref={header}
    {title}
    size={nested ? 'sm' : 'default'}
    hideDivider
    class="pagehead"
  >
    {#snippet breadcrumb()}{#if !nested}<Breadcrumb {back} />{/if}{/snippet}
    {#snippet meta()}
      {#if secondary}<code class="secondary">{secondary}</code>{/if}
      {#if count}<span class="count num muted">{counted}</span>{/if}
      {@render children?.()}
    {/snippet}
    {#snippet actions()}
      {@render filter?.()}
      {@render controls?.()}
    {/snippet}
  </PageHeader>
</Section>

<style>
  /* The page has its own inset, and the breadcrumb its own height */
  :global(.bx--page-header.pagehead) {
    padding: 0;
    margin-bottom: var(--cds-spacing-06);
  }
  :global(.pagehead h1:focus) {
    outline: none;
  }
  /* An empty row takes no gap */
  :global(.pagehead .bx--page-header__meta:not(:has(*))),
  :global(.pagehead .bx--page-header__breadcrumb-row:not(:has(*))) {
    display: none;
  }
  /* Side by side but apart, so two groups of toggles do not read as one;
     more than a phone is wide go to a second line */
  :global(.pagehead .bx--page-header__actions) {
    gap: var(--cds-spacing-03);
    flex-wrap: wrap;
    max-width: 100%;
    min-width: 0;
  }
  /* A long workflow path wraps rather than pushing a phone sideways */
  :global(.pagehead .bx--page-header__title),
  .secondary {
    overflow-wrap: anywhere;
  }
</style>
