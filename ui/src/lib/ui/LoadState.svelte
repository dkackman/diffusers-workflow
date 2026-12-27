<script lang="ts" generics="T">
  // What a resource() shows, so loading never looks like empty. The first
  // that applies: loading with nothing held (a skeleton); an error with
  // nothing held (the failure and Retry); filtered to nothing (Clear
  // filters); nothing at all (EmptyState); otherwise the content, under a line
  // saying a refresh failed when the data held is the last good read (not
  // for an outage or a lock, which the connection banner says).
  // `quiet` is a secondary panel the page reads fine without: it shows
  // nothing while loading or failed, as the offline banner already speaks.
  // The one place Carbon's EmptyState is imported (eslint.config.js)
  import Notice from './Notice.svelte'
  import type { Snippet } from 'svelte'
  import {
    Button,
    EmptyState,
    NotificationActionButton,
    SkeletonText,
  } from 'carbon-components-svelte'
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
    {#if skeleton}{@render skeleton()}{:else}<SkeletonText
        paragraph
        lines={3}
      />{/if}
  </div>
{:else if of.status === 'error' && !held}
  <LoadFailed verb="load" {label} {what} error={of.error} onretry={retry} />
{:else if filtered && empty}
  <EmptyState size="sm" subtitleText="Nothing matches those filters.">
    <Button size="small" kind="tertiary" onclick={() => onclear?.()}>
      Clear filters
    </Button>
  </EmptyState>
{:else if empty}
  <EmptyState size="sm">
    {#snippet illustration()}{@render emptyIcon?.()}{/snippet}
    {#snippet subtitleChildren()}{@render emptyText?.()}{/snippet}
  </EmptyState>
{:else}
  {#if !quiet && held && described && !bannerSays && (of.stale || of.status === 'error')}
    <Notice
      kind="warning"
      role="alert"
      title="Couldn't refresh {label}: {described.title}"
    >
      {#snippet actions()}
        <NotificationActionButton onclick={retry}>
          Retry
        </NotificationActionButton>
      {/snippet}
    </Notice>
  {/if}
  {@render children?.(of.data as T)}
{/if}
