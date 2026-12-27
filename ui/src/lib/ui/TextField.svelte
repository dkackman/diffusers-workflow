<script lang="ts">
  import type { HTMLInputAttributes } from 'svelte/elements'
  import { Input } from '../kit/input'
  import FieldFrame, { type FieldProps } from './FieldFrame.svelte'

  // A line of text, with its name, hint and error
  let {
    value = $bindable(),
    ref = $bindable(null),
    type = 'text',
    ...rest
  }: FieldProps & {
    id?: string
    ref?: HTMLInputElement | null
    type?: 'text' | 'password' | 'number'
  } & Omit<
      HTMLInputAttributes,
      'id' | 'type' | 'class' | 'size' | 'files' | 'children'
    > = $props()
</script>

<FieldFrame {...rest}>
  {#snippet children(control)}
    <Input
      {type}
      bind:ref={() => ref, (to) => (ref = to as HTMLInputElement | null)}
      bind:value
      {...control}
    />
  {/snippet}
</FieldFrame>
