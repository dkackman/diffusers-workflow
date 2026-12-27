<script lang="ts">
  import type { ComponentProps, Snippet } from 'svelte'
  import { Checkbox } from '../kit/checkbox'
  import { Label } from '../kit/label'

  // A box to tick, named by the words beside it
  const uid = $props.id()
  let {
    id = uid,
    checked = $bindable(false),
    label = '',
    children,
    hideLabel = false,
    title,
    class: extra = '',
    ...rest
  }: {
    label?: string
    /** The words, when they are more than text */
    children?: Snippet
    hideLabel?: boolean
    title?: string
    class?: string
  } & Omit<
    ComponentProps<typeof Checkbox>,
    'class' | 'title' | 'children'
  > = $props()
</script>

<span class={['inline-flex items-center gap-2', extra]} {title}>
  <Checkbox
    {id}
    bind:checked
    aria-label={hideLabel ? label : undefined}
    {...rest}
  />
  {#if !hideLabel}<Label for={id} class="font-normal">
      {#if children}<span>{@render children()}</span>{:else}{label}{/if}
    </Label>{/if}
</span>
