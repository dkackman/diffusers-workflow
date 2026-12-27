<script lang="ts">
  import type { Snippet } from 'svelte'

  let { term, children }: { term: string; children?: Snippet } = $props()
</script>

<dt class="text-muted-foreground">{term}</dt>
<dd class="min-w-0 wrap-anywhere">{@render children?.()}</dd>
