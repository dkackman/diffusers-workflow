<script lang="ts" module>
  import type { Component } from 'svelte'

  // Each page's module once read, so a second visit draws it at once
  const read = new WeakMap<object, unknown>()
</script>

<script lang="ts" generics="Props extends Record<string, unknown>">
  // A page whose code is fetched when it is first opened (App.svelte): what
  // the first load of every other page does not carry. A failure is a server
  // out of reach, or one updated since this page loaded, whose old files are
  // gone: reloading the page mends both
  import { SkeletonText } from 'carbon-components-svelte'
  import LoadFailed from './LoadFailed.svelte'

  let {
    load,
    props,
  }: {
    load: () => Promise<{ default: Component<Props> }>
    props: Props
  } = $props()

  const page = async (from: typeof load) => {
    const { default: Page } = await from()
    read.set(from, Page)
    return Page
  }
  const Held = $derived(read.get(load) as Component<Props> | undefined)
</script>

{#if Held}
  <Held {...props} />
{:else}
  {#await page(load)}
    <div role="status" aria-label="loading the page">
      <SkeletonText heading />
      <SkeletonText paragraph lines={3} />
    </div>
  {:then Page}
    <Page {...props} />
  {:catch error}
    <LoadFailed
      verb="load"
      label="this page"
      {error}
      onretry={() => location.reload()}
    />
  {/await}
{/if}
