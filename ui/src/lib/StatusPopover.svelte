<script lang="ts">
  import type { Snippet } from 'svelte'
  import Popover from './ui/Popover.svelte'
  import ServerHealthList from './ServerHealthList.svelte'

  let {
    open = $bindable(false),
    trigger,
  }: { open?: boolean; trigger: Snippet } = $props()
</script>

<Popover bind:open label="server status" {trigger} align="end">
  <ServerHealthList onnavigate={() => (open = false)} />
</Popover>
