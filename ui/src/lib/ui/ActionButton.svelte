<script lang="ts" generics="A extends unknown[], R">
  import type { Component, Snippet } from 'svelte'
  import { Button, type ButtonProps } from '../kit/button'
  import IconButton from './IconButton.svelte'
  import type { Action } from '../action.svelte'

  // A button that runs an action(): busy, and refusing a second press, while
  // it runs. With an `icon` and no words it is an icon button, named by
  // `label`
  let {
    act,
    args = [] as unknown as A,
    icon,
    label = '',
    variant = 'outline',
    size = 'sm',
    disabled = false,
    children,
    ...rest
  }: {
    act: Action<A, R>
    args?: A
    icon?: Component<{ fill?: string }>
    label?: string
    children?: Snippet
    title?: string
  } & Omit<ButtonProps, 'children' | 'onclick' | 'title'> = $props()

  const shared = $derived({
    ...rest,
    variant,
    disabled: disabled || act.busy,
    'aria-busy': act.busy,
    onclick: () => void act.run(...args),
  })
</script>

{#if icon}<IconButton {icon} {label} {...shared} />
{:else}<Button {size} {...shared}>{@render children?.()}</Button>{/if}
