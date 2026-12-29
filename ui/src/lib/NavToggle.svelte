<script lang="ts">
  import PanelLeft from '@lucide/svelte/icons/panel-left'
  import { useSidebar } from './kit/sidebar'
  import IconButton from './ui/IconButton.svelte'

  // Shuts the nav to its icons and opens it again; on a phone, where it lies
  // over the page, brings it in
  const nav = useSidebar()
  const open = $derived(nav.isMobile ? nav.openMobile : nav.open)
</script>

<IconButton
  icon={PanelLeft}
  label={open ? 'close navigation' : 'open navigation'}
  aria-expanded={open}
  class="aria-expanded:bg-transparent hover:aria-expanded:bg-muted"
  aria-controls="sidebar"
  onclick={() => nav.toggle()}
/>
