<script lang="ts" generics="T extends string">
  import type { Component } from 'svelte'
  import { ToggleGroup, ToggleGroupItem } from '../kit/toggle-group'

  // One choice from a few, side by side: the editor's view, a step's detail
  // level, the shape filter, a picker's tabs. A tag that several can hold at
  // once is the kit's Toggle, not this.
  let {
    options,
    value,
    onselect,
    label,
  }: {
    options: {
      value: T
      label: string
      title?: string
      icon?: Component<{ size?: number }>
    }[]
    value: NoInfer<T>
    onselect: (value: NoInfer<T>) => void
    label: string
  } = $props()
</script>

<!-- More choices than the window is wide scroll by themselves. One is always
     on: a press on it changes nothing. `multiple` with one held, so each reads as
     a pressed button; `single` reads as radio buttons -->
<div class="max-w-full overflow-x-auto">
  <ToggleGroup
    type="multiple"
    variant="outline"
    size="sm"
    aria-label={label}
    bind:value={
      () => [value] as string[],
      (to) => {
        const picked = to.find((v) => v !== value)
        if (picked) onselect(picked as T)
      }
    }
  >
    {#each options as option (option.value)}
      <ToggleGroupItem value={option.value} title={option.title}>
        {#if option.icon}<option.icon />{/if}
        {option.label}
      </ToggleGroupItem>
    {/each}
  </ToggleGroup>
</div>
