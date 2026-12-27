<script lang="ts" generics="T extends string">
  import type { Component } from 'svelte'
  import { ToggleButton, ToggleButtonGroup } from 'carbon-components-svelte'

  // One choice from a few, side by side: the editor's view, a step's detail
  // level, the shape filter, a picker's tabs. A tag that several can hold at
  // once is Carbon's SelectableTag, not this.
  let {
    options,
    value,
    onselect,
    label,
    size = 'md',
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
    size?: 'sm' | 'md'
  } = $props()
</script>

<div class="segmented">
  <ToggleButtonGroup
    selectionMode="single"
    required
    aria-label={label}
    {size}
    selected={[value]}
    on:change={({ detail }) => onselect(detail[0] as T)}
  >
    {#each options as option (option.value)}
      <ToggleButton
        value={option.value}
        icon={option.icon}
        title={option.title}
      >
        {option.label}
      </ToggleButton>
    {/each}
  </ToggleButtonGroup>
</div>

<style>
  /* More choices than the window is wide scroll by themselves */
  .segmented {
    max-width: 100%;
    overflow-x: auto;
  }
</style>
