<script lang="ts">
  import type { HTMLInputAttributes } from 'svelte/elements'
  import { Search } from '@lucide/svelte'
  import { Input } from '../kit/input'

  // The box that filters a list: `label` names it, the placeholder says what
  // it looks through
  let {
    value = $bindable(''),
    label,
    class: extra = '',
    ...rest
  }: { label: string; class?: string } & Omit<
    HTMLInputAttributes,
    'type' | 'class' | 'files'
  > = $props()
</script>

<div class={['relative w-64 max-md:w-full', extra]}>
  <Search
    size={14}
    class="text-muted-foreground pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2"
  />
  <Input
    type="search"
    class="pl-8"
    bind:value
    aria-label={label}
    placeholder={label}
    {...rest}
  />
</div>
