<script module lang="ts">
  import { Tag } from 'carbon-components-svelte'

  const TYPES = { open: 'outline', done: 'green', abandoned: 'gray' } as const
</script>

<script lang="ts">
  import type { LedgerRequest } from '../types'

  // A request's state; an item's status (`CHIP`) and a job's (`StatusChip`)
  // are their own tags
  let { value }: { value: LedgerRequest['state'] } = $props()
</script>

<Tag size="sm" type={TYPES[value]} data-testid="state-tag">{value}</Tag>
