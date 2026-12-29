<script lang="ts">
  import type { Snippet } from 'svelte'
  import type { HTMLSelectAttributes } from 'svelte/elements'
  import { NativeSelect } from '../kit/native-select'
  import FieldFrame, { type FieldProps } from './FieldFrame.svelte'

  // One choice from a list, its options written inside as <option>s: the
  // browser's own list, so a phone shows its own picker
  let {
    value = $bindable(),
    size = 'default',
    children: options,
    ...rest
  }: FieldProps & {
    id?: string
    size?: 'sm' | 'default'
    children: Snippet
  } & Omit<HTMLSelectAttributes, 'id' | 'class' | 'size'> = $props()
</script>

<FieldFrame {...rest}>
  {#snippet children(control)}
    <NativeSelect
      {size}
      bind:value
      class={rest.inline ? '' : 'w-full'}
      {...control}
    >
      {@render options()}
    </NativeSelect>
  {/snippet}
</FieldFrame>
