<script lang="ts">
  import { Button } from 'carbon-components-svelte'
  import Download from 'carbon-icons-svelte/lib/Download.svelte'

  let {
    href,
    label = 'Download',
  }: {
    href: string
    label?: string
  } = $props()
</script>

<Button
  kind="ghost"
  size="small"
  icon={Download}
  iconDescription={label}
  {href}
  download
/>
