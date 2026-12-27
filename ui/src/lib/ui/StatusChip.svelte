<script module lang="ts">
  import type { ComponentProps } from 'svelte'
  import { Tag } from 'carbon-components-svelte'

  // Carbon has no yellow tag, so what wants the person is magenta
  const TYPES: Record<string, ComponentProps<Tag>['type']> = {
    running: 'blue',
    succeeded: 'green',
    failed: 'red',
    cancelled: 'magenta',
  }
</script>

<script lang="ts">
  // A job's status as a Carbon Tag, so a status has one colour wherever it is
  // shown: the Jobs page, the job header, the Overview and a request take. A
  // request *item's* tag is a different thing (`itemState.ts`, `StateTag`)
  // and stays separate by design.
  let {
    status,
    label,
    size = 'sm',
  }: { status: string; label?: string; size?: 'sm' | 'md' } = $props()
</script>

<Tag type={TYPES[status] ?? 'gray'} {size}>{label ?? status}</Tag>
