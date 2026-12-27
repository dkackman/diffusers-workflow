<script lang="ts">
  // A file's role in its run, as a small tag - the gallery's main axis.
  // Nothing for a file whose run does not say
  import { Badge } from '../kit/badge'

  let {
    role,
  }: { role: 'final' | 'intermediate' | 'input' | null | undefined } = $props()
  const LOOK = {
    final: { text: 'Final', variant: 'default' },
    intermediate: { text: 'Intermediate', variant: 'secondary' },
    input: { text: 'Input', variant: 'outline' },
  } as const
</script>

{#if role}
  <Badge variant={LOOK[role].variant} data-role={role}>{LOOK[role].text}</Badge>
{/if}
