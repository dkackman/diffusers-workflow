<script module lang="ts">
  import { Badge, type BadgeVariant } from '../kit/badge'

  const TONE: Record<string, BadgeVariant> = {
    running: 'running',
    succeeded: 'success',
    failed: 'destructive',
    cancelled: 'warning',
  }
</script>

<script lang="ts">
  // A job's status as a dot and a word, so a status has one colour wherever it is
  // shown: the Jobs page, the job header, the Overview and a request take. A
  // request *item's* tag is a different thing (`itemState.ts`, `StateTag`)
  // and stays separate by design.
  let { status, label }: { status: string; label?: string } = $props()
</script>

<Badge variant={TONE[status] ?? 'secondary'} data-slot="status">
  <span class="size-1.5 rounded-full bg-current"></span>{label ?? status}
</Badge>
