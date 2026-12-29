<script lang="ts">
  import * as Breadcrumb from './kit/breadcrumb'
  import { route } from './router.svelte'
  import {
    SECTION_LABELS,
    sectionLabel,
    serverHref,
    sharedHref,
    wsHref,
  } from './routes'
  import { wsColor } from './wsColor'
  import LastUsed from './LastUsed.svelte'

  // `back`: the page this one was opened from, when it is not the section
  let { back }: { back?: { href: string; label: string } } = $props()

  // group / section, each a link; the section's rest (a workflow or job
  // name) is the page's own h1, not the crumb's
  type Crumb = { label: string; href?: string; dot?: string }
  const crumbs = $derived.by((): Crumb[] => {
    const view = route.view
    if (view.kind === 'ws')
      return [
        {
          label: view.workspace,
          href: wsHref(view.workspace, 'overview'),
          dot: wsColor(view.workspace),
        },
        {
          label: sectionLabel(view),
          href: wsHref(view.workspace, view.section),
        },
      ]
    if (view.kind === 'shared')
      return [
        { label: SECTION_LABELS.groups.shared, href: sharedHref('prompts') },
        { label: sectionLabel(view), href: sharedHref(view.section) },
      ]
    if (view.kind === 'server')
      return [
        { label: SECTION_LABELS.groups.server, href: serverHref('activity') },
        { label: sectionLabel(view), href: serverHref(view.section) },
      ]
    // a page that is not there has nowhere to link to
    return [{ label: sectionLabel(view) }]
  })
  const trail: Crumb[] = $derived(
    back && !crumbs.some((crumb) => crumb.href === back.href)
      ? [crumbs[0], back, ...crumbs.slice(1)]
      : crumbs,
  )
</script>

<div class="flex min-w-0 items-center gap-3">
  <Breadcrumb.Root aria-label="breadcrumb" class="min-w-0">
    <Breadcrumb.List class="flex-nowrap gap-1.5!">
      <!-- keyed by position: on an overview route both crumbs share an href -->
      {#each trail as crumb, i (i)}
        {#if i}<Breadcrumb.Separator />{/if}
        <Breadcrumb.Item class="min-w-0">
          <!-- the workspace's identity dot, as in the sidebar -->
          {#if crumb.dot}
            <span
              class="dot size-2 shrink-0 rounded-full"
              style:background={crumb.dot}
            ></span>
          {/if}
          {#if crumb.href}
            <Breadcrumb.Link
              class={['truncate', i === trail.length - 1 && 'text-foreground']}
              href={crumb.href}
            >
              {crumb.label}
            </Breadcrumb.Link>
          {:else}
            <Breadcrumb.Page class="truncate">{crumb.label}</Breadcrumb.Page>
          {/if}
        </Breadcrumb.Item>
      {/each}
    </Breadcrumb.List>
  </Breadcrumb.Root>
  {#if route.view.kind === 'ws'}<LastUsed name={route.view.workspace} />{/if}
</div>
