<script lang="ts">
  import type { Component } from 'svelte'
  import { Button, type ButtonProps } from '../kit/button'

  // A button that is an icon alone: `label` is its name, and its tooltip
  // unless a `title` says more
  let {
    icon: Icon,
    label,
    title = label,
    variant = 'ghost',
    size = 'icon-sm',
    ref = $bindable(null),
    ...rest
  }: {
    icon: Component<{ fill?: string }>
    label: string
    title?: string | null
  } & Omit<ButtonProps, 'children' | 'title' | 'aria-label'> = $props()
</script>

<Button bind:ref {variant} {size} aria-label={label} {title} {...rest}>
  <Icon />
</Button>
