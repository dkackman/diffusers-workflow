<script lang="ts">
  import type { Snippet } from 'svelte'

  // Names and their values, one pair to a line (Fact.svelte)
  let {
    class: extra,
    children,
    ...rest
  }: { class?: string; children: Snippet; 'aria-label'?: string } = $props()
</script>

<dl
  class={[
    'grid grid-cols-[minmax(6rem,auto)_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-sm',
    extra,
  ]}
  {...rest}
>
  {@render children()}
</dl>
