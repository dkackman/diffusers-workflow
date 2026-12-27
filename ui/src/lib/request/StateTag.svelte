<script module lang="ts">
  import { Badge } from '../kit/badge'

  const LOOK = {
    open: 'outline',
    done: 'success',
    abandoned: 'secondary',
  } as const
</script>

<script lang="ts">
  import type { LedgerRequest } from '../types'

  // A request's state; an item's status (`CHIP`) and a job's (`StatusChip`)
  // are their own tags
  let { value }: { value: LedgerRequest['state'] } = $props()
</script>

<Badge variant={LOOK[value]} data-testid="state-tag">{value}</Badge>
