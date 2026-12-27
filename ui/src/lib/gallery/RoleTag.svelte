<script lang="ts">
  // A file's role in its run, as a small tag - the gallery's main axis.
  // Nothing for a file whose run does not say
  import { Tag } from 'carbon-components-svelte'

  let {
    role,
  }: { role: 'final' | 'intermediate' | 'input' | null | undefined } = $props()
  const LOOK = {
    final: { text: 'Final', type: 'blue' },
    intermediate: { text: 'Intermediate', type: 'gray' },
    input: { text: 'Input', type: 'outline' },
  } as const
</script>

{#if role}
  <Tag size="sm" type={LOOK[role].type} data-role={role}>{LOOK[role].text}</Tag>
{/if}
