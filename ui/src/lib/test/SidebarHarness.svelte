<script lang="ts">
  import { Provider } from '../kit/sidebar'
  import Sidebar from '../Sidebar.svelte'

  // The Sidebar inside the provider App.svelte puts round it
  let { open = true }: { open?: boolean } = $props()
</script>

<Provider {open}><Sidebar /></Provider>
