<script lang="ts">
  import { Progress } from '../kit/progress'

  // How far along something is: a bar under what it measures, a line under
  // that. With no value the bar just moves
  let {
    label,
    value,
    max = 100,
    note,
    failed = false,
  }: {
    label: string
    value?: number | null
    max?: number
    note?: string
    failed?: boolean
  } = $props()
</script>

<div class="w-full min-w-0 space-y-1.5">
  <div class="wrap-anywhere">{label}</div>
  <Progress
    aria-label={label}
    value={value ?? null}
    {max}
    class={[
      failed && '**:data-[slot=progress-indicator]:bg-destructive',
      value == null &&
        !failed &&
        '**:data-[slot=progress-indicator]:animate-pulse',
    ]
      .filter(Boolean)
      .join(' ')}
  />
  {#if note}
    <div class={['text-xs tabular-nums', failed ? 'error' : 'muted']}>
      {note}
    </div>
  {/if}
</div>
