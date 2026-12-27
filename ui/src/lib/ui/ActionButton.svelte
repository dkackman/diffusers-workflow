<script lang="ts" generics="A extends unknown[], R">
  import type { ComponentProps, Snippet } from 'svelte'
  import { Button } from 'carbon-components-svelte'
  import type { Action } from '../action.svelte'

  // A Carbon Button that runs an action(): busy, and refusing a second
  // press, while it runs. With an `icon` and no words it is an icon button,
  // named by `iconDescription`
  let {
    act,
    args = [] as unknown as A,
    children,
    kind = 'tertiary',
    size = 'small',
    disabled = false,
    ...rest
  }: {
    act: Action<A, R>
    args?: A
    children?: Snippet
  } & Omit<
    ComponentProps<Button>,
    'children' | 'loading' | 'onclick'
  > = $props()

  const shared = $derived({
    ...rest,
    kind,
    size,
    disabled: disabled || act.busy,
    'aria-busy': act.busy,
    onclick: () => void act.run(...args),
  })
</script>

<!-- Carbon asks whether a label was written inside it, so one passed on as
     a prop would leave an icon alone -->
{#if children}<Button {...shared}>{@render children()}</Button>
{:else}<Button {...shared} />{/if}
