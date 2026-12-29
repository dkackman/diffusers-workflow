<script module lang="ts">
  import type { Snippet } from 'svelte'

  /** What every field takes besides its control's own attributes */
  export type FieldProps = {
    /** Names the field; `hideLabel` keeps it for a screen reader alone */
    label?: string
    hideLabel?: boolean
    /** What the field wants, in a line under it */
    hint?: string
    /** Why its value will not do: shown in place of the hint */
    error?: string | null
    /** The label beside the control, not over it */
    inline?: boolean
    class?: string
  }
</script>

<script lang="ts">
  import { FieldDescription, FieldError, FieldLabel } from '../kit/field'

  // What stands round a control: its name, and the line under it. A field
  // passes on every prop it was given; `children` is handed what is the
  // control's: its id, what describes it, and the attributes that are left
  const uid = $props.id()
  let {
    id = uid,
    label,
    hideLabel = false,
    hint,
    error,
    inline = false,
    class: extra,
    children,
    ...rest
  }: FieldProps & {
    id?: string
    children: Snippet<[Record<string, unknown> & { id: string }]>
    [attribute: string]: unknown
  } = $props()

  const control = $derived({
    id,
    'aria-invalid': error ? ('true' as const) : undefined,
    'aria-describedby': error ? `${id}-error` : hint ? `${id}-hint` : undefined,
    ...rest,
  })
</script>

<div
  data-slot="field"
  class={[
    'min-w-0',
    inline ? 'flex items-center gap-2' : 'flex flex-col gap-1.5',
    extra,
  ]}
>
  {#if label}
    <FieldLabel for={id} class={hideLabel ? 'sr-only w-px!' : ''}>
      {label}
    </FieldLabel>
  {/if}
  {@render children(control)}
  {#if error}
    <FieldError id="{id}-error" class="text-xs">
      {error}
    </FieldError>
  {:else if hint}
    <FieldDescription id="{id}-hint" class="text-xs">{hint}</FieldDescription>
  {/if}
</div>
