<script lang="ts">
  import type { HTMLAttributes } from 'svelte/elements'

  // A bordered surface that holds one thing of a page. A container query
  // inside it answers to its width: an editor panel sits three levels deep and
  // in a half-width split view, where a media query would fire long after it
  // has run out of room
  let {
    flush = false,
    class: extra,
    children,
    ...rest
  }: { flush?: boolean } & HTMLAttributes<HTMLDivElement> = $props()
</script>

<div
  data-slot="box"
  class={[
    'bg-card text-card-foreground @container rounded-lg border',
    !flush && 'p-3',
    extra,
  ]}
  {...rest}
>
  {@render children?.()}
</div>
