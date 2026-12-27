<script lang="ts">
  // The one inline notice: Carbon's, as wide as its place and tinted rather
  // than filled. It stays until what it says is over; with `onclose` the
  // reader can put it away
  import type { ComponentProps, Snippet } from 'svelte'
  import { InlineNotification } from 'carbon-components-svelte'

  let {
    title = '',
    heading,
    actions: buttons,
    children: more,
    onclose,
    ...rest
  }: {
    title?: string
    /** The title, when it holds more than words */
    heading?: Snippet
    /** `NotificationActionButton`s */
    actions?: Snippet
    children?: Snippet
    onclose?: () => void
  } & Pick<
    ComponentProps<InlineNotification>,
    'kind' | 'role' | 'subtitle' | 'fullWidth' | 'closeButtonDescription'
  > & { class?: string; 'data-batch'?: string } = $props()
</script>

<InlineNotification
  lowContrast
  fullWidth
  hideCloseButton={!onclose}
  on:close={() => onclose?.()}
  {...rest}
>
  {#snippet titleChildren()}
    {#if heading}{@render heading()}{:else}{title}{/if}
  {/snippet}
  {@render more?.()}
  {#snippet actions()}{@render buttons?.()}{/snippet}
</InlineNotification>
