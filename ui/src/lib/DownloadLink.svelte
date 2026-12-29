<script lang="ts">
  import IconButton from './ui/IconButton.svelte'
  import Download from '@lucide/svelte/icons/download'

  let {
    href,
    label = 'Download',
  }: {
    href: string
    label?: string
  } = $props()
</script>

<IconButton icon={Download} {label} {href} download />
