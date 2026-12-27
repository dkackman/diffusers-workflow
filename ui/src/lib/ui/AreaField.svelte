<script lang="ts">
  import type { HTMLTextareaAttributes } from 'svelte/elements'
  import { Textarea } from '../kit/textarea'
  import FieldFrame, { type FieldProps } from './FieldFrame.svelte'

  // Several lines of text, with their name, hint and error. `grow` makes the
  // box as tall as what is in it; without it `rows` stands
  let {
    value = $bindable(),
    ref = $bindable(null),
    grow = false,
    mono = false,
    ...rest
  }: FieldProps & {
    id?: string
    ref?: HTMLTextAreaElement | null
    grow?: boolean
    /** Text the engine reads */
    mono?: boolean
  } & Omit<HTMLTextareaAttributes, 'id' | 'class' | 'children'> = $props()
</script>

<FieldFrame {...rest}>
  {#snippet children(control)}
    <Textarea
      bind:ref={() => ref, (to) => (ref = to as HTMLTextAreaElement | null)}
      bind:value
      class={[!grow && 'field-sizing-fixed min-h-0', mono && 'font-mono']
        .filter(Boolean)
        .join(' ')}
      {...control}
    />
  {/snippet}
</FieldFrame>
