<script lang="ts">
  import { Skeleton } from '../kit/skeleton'

  // Words on their way, the last line short
  let { lines = 3 }: { lines?: number } = $props()
</script>

<div class="space-y-2 py-1">
  {#each { length: lines }, i (i)}
    <Skeleton class={i === lines - 1 ? 'h-4 w-2/3' : 'h-4 w-full'} />
  {/each}
</div>
