<script lang="ts" generics="T">
  // What a resource() shows, so loading never looks like empty. The first
  // that applies: loading with nothing held (a skeleton); an error with
  // nothing held (the failure and Retry); filtered to nothing (Clear
  // filters); nothing at all (EmptyState); otherwise the content, under a line
  // saying a refresh failed when the data held is the last good read (not
  // for an outage or a lock, which the connection banner says).
  // `quiet` is a secondary panel the page reads fine without: it shows
  // nothing while loading or failed, as the offline banner already speaks.
  // The one place the kit's Empty is imported (eslint.config.js)
  import Notice from './Notice.svelte'
  import type { Snippet } from 'svelte'
  import { Button } from '../kit/button'
  import SkeletonLines from './SkeletonLines.svelte'
  import * as Empty from '../kit/empty'
  import { describeError } from '../apiErrors'
  import type { Resource } from '../resource.svelte'
  import LoadFailed from './LoadFailed.svelte'

  let {
    of,
    label,
    what,
    quiet = false,
    empty = false,
    filtered = false,
    onclear,
    emptyIcon,
    emptyText,
    skeleton,
    children,
  }: {
    of: Resource<T>
    /** What is loaded, as in "Couldn't load <label>" */
    label: string
    /** What a 404 is about, as in "<what> wasn't found"; "That" by default */
    what?: string
    /** A secondary panel: no skeleton, no failure panel, no refresh line */
    quiet?: boolean
    empty?: boolean
    filtered?: boolean
    onclear?: () => void
    emptyIcon?: Snippet
    emptyText?: Snippet
    skeleton?: Snippet
    /** None when the content sits outside, beside the states this shows */
    children?: Snippet<[T]>
  } = $props()

  const held = $derived(of.data !== undefined)
  const described = $derived(
    of.error === undefined ? null : describeError(of.error, what),
  )
  // Out of reach or locked is the connection banner's to say, once, with
  // its own Retry now / Enter token: the line would say it twice
  const bannerSays = $derived(
    described?.kind === 'offline' || described?.kind === 'locked',
  )
  const retry = () => void of.reload()
</script>

{#if quiet && !held && of.status !== 'ready'}
  <!-- nothing: loading or failed, the page reads fine without it -->
{:else if of.status === 'loading' && !held}
  <div role="status" aria-label="loading {label}">
    {#if skeleton}{@render skeleton()}{:else}<SkeletonLines lines={3} />{/if}
  </div>
{:else if of.status === 'error' && !held}
  <LoadFailed verb="load" {label} {what} error={of.error} onretry={retry} />
{:else if filtered && empty}
  <Empty.Root class="border py-10">
    <Empty.Description>Nothing matches those filters.</Empty.Description>
    <Button size="sm" variant="outline" onclick={() => onclear?.()}>
      Clear filters
    </Button>
  </Empty.Root>
{:else if empty}
  <Empty.Root class="border py-10">
    <Empty.Header>
      {#if emptyIcon}
        <Empty.Media variant="icon">{@render emptyIcon()}</Empty.Media>
      {/if}
      <Empty.Description>{@render emptyText?.()}</Empty.Description>
    </Empty.Header>
  </Empty.Root>
{:else}
  {#if !quiet && held && described && !bannerSays && (of.stale || of.status === 'error')}
    <Notice
      kind="warning"
      role="alert"
      title="Couldn't refresh {label}: {described.title}"
    >
      {#snippet actions()}
        <Button size="sm" variant="outline" onclick={retry}>Retry</Button>
      {/snippet}
    </Notice>
  {/if}
  {@render children?.(of.data as T)}
{/if}
