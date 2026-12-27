<script lang="ts">
  import { Spinner } from '../kit/spinner'

  // Something is under way, and what
  let { label }: { label: string } = $props()
</script>

<span class="text-running inline-flex items-center gap-1.5 whitespace-nowrap">
  <Spinner
    class="size-3.5"
    aria-label={undefined}
    role={undefined}
    aria-hidden="true"
  />
  {label}
</span>
